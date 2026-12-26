#include "core/device.h"
#include "core/evictable_kv_pool.h"
#include "cuda_availability.h"
#include "models/qwen3_5/program/storage/host_kv_store.h"
#include "models/qwen3_5/program/storage/kv_prompt_window.h"
#include "models/qwen3_5/program/storage/kv_recall.h"
#include "models/qwen3_5/program/storage/kv_store.h"
#include "models/qwen3_5/program/storage/state_store.h"

#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/state_image.h"
#include "ninfer/ops/kv_recall.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <new>
#include <optional>
#include <string_view>
#include <vector>

namespace {

namespace q36   = ninfer::models::qwen3_5;
namespace store = ninfer::models::qwen3_5::detail;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

using ninfer::test::cuda_unavailable;

std::vector<std::int32_t> read_block_table(const ninfer::KVExecutionTablePool& tables,
                                           std::int32_t row, std::size_t count) {
    const ninfer::Tensor source = tables.matrix().slice(1, row, 1).view(
        {static_cast<std::int32_t>(tables.logical_page_capacity())});
    std::vector<std::int32_t> values(count);
    CUDA_CHECK(cudaMemcpy(values.data(), source.data, values.size() * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    return values;
}

void test_state_store(ninfer::DeviceContext& device) {
    q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 1,
                .conv_channels  = 8,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 4,
                .slot_count     = 4,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 8,
        .dflash_local =
            q36::DFlashLocalStateSpec{.layers = 1, .capacity = 8, .kv_heads = 2, .head_dim = 4},
    };
    ninfer::LayoutBuilder builder;
    const q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    ninfer::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool physical({arena.base(), arena.capacity()}, layout);
    q36::HostStatePool host(layout.host, 2);
    store::StateImageStore images(
        physical, &host, static_cast<std::uint32_t>(physical.slot_count()) + host.capacity());

    const auto source = images.reserve_reset(device.stream);
    expect(source.has_value(), "state source allocation");
    const std::int32_t original_slot = images.physical_slot(*source);
    images.freeze(*source);
    images.move_checkpoint_to_active(*source);
    expect(images.physical_slot(*source) == original_slot &&
               images.role(*source) == store::StateImageRole::ActiveMutable,
           "private Move preserves the logical image and physical slot");
    images.freeze(*source);
    const auto destination = images.reserve_destination();
    expect(destination.has_value(), "state destination reservation");
    const store::StateImageSelectors selectors = images.begin_fork(*source, *destination);
    expect(selectors.source >= 0 && selectors.destination >= 0 &&
               selectors.source != selectors.destination,
           "fork resolves distinct physical selectors");
    expect(images.can_release_source_after_fork_abort(*source, *destination, 0) &&
               images.can_release_destination_after_fork_abort(*source, *destination, 0),
           "fork release preflight accounts for its source and destination pins");
    const auto concurrent_destination = images.reserve_destination();
    expect(concurrent_destination.has_value(), "concurrent fork destination reservation");
    (void)images.begin_fork(*source, *concurrent_destination);
    expect(!images.can_release_source_after_fork_abort(*source, *destination, 0),
           "fork release preflight preserves independent source pins");
    images.abort_fork(*source, *concurrent_destination);
    expect(images.release(*concurrent_destination), "concurrent fork destination release");
    expect(images.can_release_source_after_fork_abort(*source, *destination, 0),
           "fork release preflight accepts the final source pin");
    expect(!images.release(*source) && !images.release(*destination),
           "fork pins both logical images");
    images.commit_fork(*source, *destination);
    expect(images.role(*source) == store::StateImageRole::CheckpointImmutable &&
               images.role(*destination) == store::StateImageRole::ActiveMutable,
           "fork commit preserves source and activates destination");
    images.retain_checkpoint_reference(*source);
    const std::uint64_t rewrite_epoch = images.content_epoch(*source);
    images.freeze(*destination);
    const std::uint64_t recycled_epoch = images.recycle_checkpoint_destination(*source);
    const auto rotated_selectors       = images.begin_fork(*destination, *source);
    expect(rotated_selectors.source != rotated_selectors.destination && images.occupied() == 2,
           "rewrite rotation remains within two StateImages");
    images.abort_fork(*destination, *source);
    images.restore_recycled_checkpoint(*source, recycled_epoch);
    images.thaw(*destination);
    expect(images.content_epoch(*source) == rewrite_epoch &&
               images.checkpoint_references(*source) == 1,
           "aborted rewrite rotation restores the prior checkpoint identity");

    images.freeze(*destination);
    (void)images.recycle_checkpoint_destination(*source);
    (void)images.begin_fork(*destination, *source);
    images.commit_fork(*destination, *source);
    images.retain_checkpoint_reference(*destination);
    images.release_checkpoint_reference(*destination);
    expect(images.release(*destination) && images.release(*source) && images.occupied() == 0,
           "rotated state image ownership closes after release");
    expect(!images.valid(*source), "released state generation becomes stale");

    const auto reused = images.reserve_reset(device.stream);
    expect(reused.has_value() && *reused != *source, "state descriptor reuse advances generation");
    expect(images.release(*reused), "reused state image releases");

    const auto host_source = images.reserve_reset(device.stream);
    expect(host_source.has_value(), "Host state source allocation");
    device.synchronize();
    images.freeze(*host_source);
    auto d2h = images.begin_device_to_host(*host_source, device.transfer_stream);
    expect(d2h.has_value() &&
               images.residency(*host_source) == store::StateReplicaResidency::DeviceOnly,
           "incomplete State D2H does not publish a Host replica");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*d2h), true);
    expect(images.residency(*host_source) == store::StateReplicaResidency::Both,
           "State D2H backup publishes stable Both residency");

    const auto moved_device = images.reserve_logical_destination();
    expect(moved_device.has_value(), "State replica split destination allocation");
    images.split_device_replica_identity(*host_source, *moved_device);
    expect(images.residency(*host_source) == store::StateReplicaResidency::HostOnly &&
               images.residency(*moved_device) == store::StateReplicaResidency::DeviceOnly,
           "State replica identity split keeps old Host content and moves Device ownership");

    const auto fork_one = images.reserve_logical_destination();
    const auto fork_two = images.reserve_logical_destination();
    expect(fork_one && fork_two, "concurrent Host State forks reserve logical destinations");
    auto h2d_one = images.begin_host_fork(*host_source, *fork_one, device.transfer_stream);
    auto h2d_two = images.begin_host_fork(*host_source, *fork_two, device.transfer_stream);
    expect(h2d_one && h2d_two && images.source_pins(*host_source) == 2,
           "immutable Host State source supports multiple fork pins");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*h2d_one), true);
    images.publish_transfer(std::move(*h2d_two), true);
    expect(images.source_pins(*host_source) == 0 &&
               images.residency(*fork_one) == store::StateReplicaResidency::DeviceOnly &&
               images.residency(*fork_two) == store::StateReplicaResidency::DeviceOnly,
           "Host State forks publish independent Device destinations");
    expect(images.release(*host_source) && images.release(*moved_device) &&
               images.release(*fork_one) && images.release(*fork_two) && host.occupied() == 0,
           "State Host/Device replica ownership closes without leaked slots");
}

void test_kv_store(ninfer::DeviceContext& device) {
    ninfer::LayoutBuilder builder;
    ninfer::DeviceKVPagePoolSpec page_spec{
        .page_group_count = 8,
        .geometry =
            {
                .page_tokens        = static_cast<std::uint32_t>(ninfer::kPagedKVPageSize),
                .device_plane_order = ninfer::PagedKVPlaneOrder::PageMajor,
                .planes = {{.dtype = ninfer::DType::BF16, .leading_extent = 8, .head_extent = 2}},
            },
    };
    const ninfer::DeviceKVPagePoolLayout page_layout =
        ninfer::plan_device_kv_page_pool(builder, page_spec);
    const ninfer::KVExecutionTableLayout table_layout =
        ninfer::plan_kv_execution_tables(builder, {.logical_page_capacity = 4, .table_rows = 2});
    ninfer::DeviceArena arena(builder.finish(256));
    const ninfer::DeviceSpan backing{arena.base(), arena.capacity()};
    ninfer::DeviceKVPagePool physical_pages(backing, page_layout);
    ninfer::KVExecutionTablePool physical_tables(backing, table_layout, physical_pages);
    const ninfer::HostKVPageLayout host_layout =
        ninfer::plan_host_kv_page_layout(physical_pages.geometry());
    const std::array host_layouts{host_layout};
    ninfer::HostKVArena host_arena(host_layout.page_stride * 8, host_layouts);
    store::LogicalKVPageStore pages(physical_pages, physical_pages.capacity_pages() + 8U);
    store::HostKVExtentStore extents(host_arena, 8);
    store::KVAddressSpaceStore addresses(pages, physical_tables, 4, 4);

    const auto address = addresses.create_active(3, 0, {});
    expect(address.has_value(), "active KV address allocation");
    addresses.ensure_mapped_to_tokens(*address, 65, device.stream);
    device.synchronize();
    expect(addresses.mapped_pages(*address) == 2 && addresses.committed_frontier(*address) == 0,
           "physical KV append does not publish canonical coverage before commit");
    expect(read_block_table(physical_tables, 0, 2) == std::vector<std::int32_t>({0, 1}),
           "batched KV materialization publishes the exact execution mapping");
    addresses.commit_frontier(*address, 65);
    expect(addresses.mapped_pages(*address) == 2 && addresses.entitlement(*address) == 3 &&
               addresses.committed_frontier(*address) == 65 && addresses.bound_row(*address) == 0,
           "KV address tracks mapped pages, entitlement, frontier, and execution row");
    // The growth-lease ladder asks whether a rung fits before resizing: the answer must match
    // what the resize itself would do, in and out of space, and leave the entitlement alone.
    expect(addresses.can_resize_entitlement(*address, 4) &&
               addresses.can_resize_entitlement(*address, 2) &&
               !addresses.can_resize_entitlement(*address, 1) &&
               !addresses.can_resize_entitlement(*address, 5),
           "entitlement feasibility disagrees with mapped pages or page capacity");
    {
        std::optional<ninfer::DeviceKVPageReservation> held = physical_pages.reserve(5);
        expect(held.has_value(), "pool pressure reservation");
        const bool fits = addresses.can_resize_entitlement(*address, 4);
        bool threw      = false;
        try {
            addresses.resize_entitlement(*address, 4);
        } catch (const std::bad_alloc&) { threw = true; }
        expect(!fits && threw && addresses.entitlement(*address) == 3,
               "entitlement feasibility missed a full pool, or the failed resize changed it");
        held->clear();
    }
    expect(addresses.can_resize_entitlement(*address, 4) && addresses.entitlement(*address) == 3,
           "entitlement feasibility did not recover when the pool freed space");
    expect(pages.active_address_references(addresses.logical_page(*address, 0)) == 1 &&
               pages.active_address_references(addresses.logical_page(*address, 1)) == 1,
           "active KV membership is counted on each logical page");
    addresses.ensure_mapped_to_tokens(*address, 129, device.stream);
    device.synchronize();
    expect(read_block_table(physical_tables, 0, 3) == std::vector<std::int32_t>({0, 1, 2}),
           "incremental KV materialization preserves the existing mapping prefix");
    addresses.destructive_truncate(*address, 65);
    expect(addresses.mapped_pages(*address) == 2 && addresses.entitlement(*address) == 3 &&
               addresses.committed_frontier(*address) == 65,
           "same-frontier trim releases uncommitted materialized suffix pages");
    addresses.set_checkpoint_requirement(*address, 65);
    expect(pages.occupied() == 2 && addresses.mapped_pages(*address) == 2,
           "endpoint and rewrite requirements share one ordered page mapping");
    const std::uint64_t old_epoch = addresses.content_epoch(*address, 0);

    addresses.deactivate(*address);
    expect(addresses.bound_row(*address) == -1 && addresses.entitlement(*address) == 2,
           "catalogued KV address owns no execution row or growth reservation");

    const std::array logical_pages{addresses.logical_page(*address, 0),
                                   addresses.logical_page(*address, 1)};
    expect(pages.active_address_references(logical_pages[0]) == 0 &&
               pages.active_address_references(logical_pages[1]) == 0 &&
               !addresses.has_active_reference(logical_pages[0]),
           "KV deactivation clears logical-page active references");
    addresses.set_checkpoint_requirement(*address, 32);
    expect(pages.protected_columns(logical_pages[0]) == 32 &&
               pages.protected_columns(logical_pages[1]) == 0,
           "lowered checkpoint frontier releases stale suffix protection");
    addresses.set_checkpoint_requirement(*address, 65);
    auto host_backup = extents.prepare(pages, logical_pages);
    expect(host_backup.has_value(), "Host KV extent reservation");
    const std::vector<ninfer::DeviceKVPageHandle> sources = extents.device_sources(*host_backup);
    physical_pages.copy_to_host(sources, extents.writable_view(*host_backup),
                                device.transfer_stream);
    expect(!pages.host_resident(logical_pages[0]) && !pages.host_resident(logical_pages[1]),
           "incomplete KV D2H does not publish Host replicas");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    auto host_extent = extents.publish(std::move(*host_backup));
    expect(pages.host_resident(logical_pages[0]) && pages.host_resident(logical_pages[1]),
           "KV extent publication attaches every logical Host replica");
    const std::array first_host_release{logical_pages[0]};
    expect(extents.release_page_replicas(pages, first_host_release),
           "first Host page release transaction");
    const auto retained_host_extent = pages.host_replica(logical_pages[1]).extent;
    expect(!extents.valid(host_extent) && !pages.host_resident(logical_pages[0]) &&
               extents.valid(retained_host_extent) &&
               pages.host_replica(logical_pages[1]).page_offset == 0,
           "partial Host release partitions an extent and republishes the retained run");
    const std::array second_host_release{logical_pages[1]};
    expect(extents.release_page_replicas(pages, second_host_release),
           "second Host page release transaction");
    expect(!pages.host_resident(logical_pages[1]) && host_arena.occupied_bytes() == 0,
           "partitioned Host replicas release while Device replicas survive");

    auto second_host_backup = extents.prepare(pages, logical_pages);
    expect(second_host_backup.has_value(), "second Host KV extent reservation");
    const std::vector<ninfer::DeviceKVPageHandle> second_sources =
        extents.device_sources(*second_host_backup);
    physical_pages.copy_to_host(second_sources, extents.writable_view(*second_host_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    const auto second_host_extent = extents.publish(std::move(*second_host_backup));
    expect(pages.drop_device_replica(logical_pages[0]) &&
               pages.drop_device_replica(logical_pages[1]) && !extents.release(second_host_extent),
           "Host-only KV pages remain valid and cannot lose their last replica");
    const std::array last_reference_release{store::HostKVPageReplicaRelease{
        .pages = &pages,
        .page  = logical_pages[1],
    }};
    const std::array seven_page_request{
        ninfer::HostKVAllocationRequest{.layout = &host_layout, .pages = 7}};
    const std::array eight_page_request{
        ninfer::HostKVAllocationRequest{.layout = &host_layout, .pages = 8}};
    expect(
        extents.can_allocate_after_page_releases({}, last_reference_release, seven_page_request) &&
            !extents.can_allocate_after_page_releases({}, last_reference_release,
                                                      eight_page_request),
        "last address-reference release contributes exact Host allocation credit");
    auto restore_reservation = physical_pages.reserve(2);
    expect(restore_reservation.has_value(), "KV Host restore Device reservation");
    const std::array restore_destinations{
        pages.reserve_device_replica(logical_pages[0], *restore_reservation),
        pages.reserve_device_replica(logical_pages[1], *restore_reservation)};
    physical_pages.copy_from_host(extents.view(second_host_extent), restore_destinations,
                                  device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    pages.publish_device_replica(logical_pages[0]);
    pages.publish_device_replica(logical_pages[1]);
    expect(extents.release(second_host_extent) && host_arena.occupied_bytes() == 0,
           "KV Host restore republishes Device replicas before releasing the extent");
    auto activation = addresses.prepare_activation(*address, 3, 1);
    expect(addresses.bound_row(*address) == -1 && addresses.entitlement(*address) == 2 &&
               physical_pages.reserved_pages() == 1,
           "prepared KV activation preserves the catalogued mapping until publication");
    addresses.commit_activation(std::move(activation), device.stream);
    expect(pages.active_address_references(logical_pages[0]) == 1 &&
               pages.active_address_references(logical_pages[1]) == 1,
           "KV reactivation republishes logical-page active references");
    addresses.destructive_truncate(*address, 32);
    expect(addresses.mapped_pages(*address) == 1 && addresses.entitlement(*address) == 3 &&
               addresses.committed_frontier(*address) == 32 &&
               addresses.content_epoch(*address, 0) != old_epoch,
           "destructive rewrite truncates coverage and advances content epoch");
    addresses.deactivate(*address);
    const std::array final_logical_page{addresses.logical_page(*address, 0)};
    auto final_host_backup = extents.prepare(pages, final_logical_page);
    expect(final_host_backup.has_value(), "final Host KV backup reservation");
    const auto final_sources = extents.device_sources(*final_host_backup);
    physical_pages.copy_to_host(final_sources, extents.writable_view(*final_host_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    (void)extents.publish(std::move(*final_host_backup));
    expect(addresses.release(*address), "catalogued KV address releases");
    expect(extents.release_unreferenced() == host_layout.page_stride &&
               host_arena.occupied_bytes() == 0,
           "address teardown reclaims its zero-reference Host extent");
    expect(!addresses.valid(*address) && pages.occupied() == 0 &&
               physical_pages.allocated_pages() == 0 && physical_pages.reserved_pages() == 0,
           "KV release invalidates generations and closes physical ownership");

    // Verify crosses a page boundary, but the terminal commit consumes only its first column.
    const auto terminal = addresses.create_active(3, 0, {});
    expect(terminal.has_value(), "terminal boundary KV address allocation");
    addresses.ensure_mapped_to_tokens(*terminal, 63, device.stream);
    addresses.commit_frontier(*terminal, 63);
    addresses.ensure_mapped_to_tokens(*terminal, 71, device.stream);
    device.synchronize();
    const auto terminal_mapping   = read_block_table(physical_tables, 0, 2);
    const auto unchanged_terminal = [&] {
        return addresses.mapped_pages(*terminal) == 2 &&
               addresses.committed_frontier(*terminal) == 63 &&
               addresses.entitlement(*terminal) == 3 && physical_pages.allocated_pages() == 2 &&
               physical_pages.reserved_pages() == 1 && physical_pages.available_pages() == 5 &&
               read_block_table(physical_tables, 0, 2) == terminal_mapping;
    };
    addresses.ensure_mapped_to_tokens(*terminal, 71, device.stream);
    addresses.ensure_mapped_to_tokens(*terminal, 64, device.stream);
    device.synchronize();
    expect(unchanged_terminal(), "covered KV requests preserve speculative mappings and ownership");
    bool exceeded = false;
    try {
        addresses.ensure_mapped_to_tokens(*terminal, 193, device.stream);
    } catch (const std::invalid_argument&) { exceeded = true; }
    expect(exceeded && unchanged_terminal(),
           "KV coverage beyond entitlement fails without mutation");
    addresses.commit_frontier(*terminal, 64);
    addresses.destructive_truncate(*terminal, 64);
    expect(addresses.mapped_pages(*terminal) == 1 &&
               addresses.committed_frontier(*terminal) == 64 &&
               addresses.entitlement(*terminal) == 3 && physical_pages.allocated_pages() == 1 &&
               physical_pages.reserved_pages() == 2 && physical_pages.available_pages() == 5,
           "terminal trim returns the uncommitted page to the same active reservation");
    addresses.deactivate(*terminal);
    expect(addresses.release(*terminal) && physical_pages.allocated_pages() == 0 &&
               physical_pages.reserved_pages() == 0 && physical_pages.available_pages() == 8,
           "terminal settlement releases both mappings and unused growth");

    const auto snapshot_source      = addresses.create_active(3, 0, {});
    const auto snapshot_destination = addresses.create_inactive();
    expect(snapshot_source && snapshot_destination, "active KV snapshot endpoints allocate");
    addresses.ensure_mapped_to_tokens(*snapshot_source, 65, device.stream);
    addresses.commit_frontier(*snapshot_source, 65);
    const auto snapshot_full = addresses.logical_page(*snapshot_source, 0);
    const auto snapshot_tail = addresses.logical_page(*snapshot_source, 1);
    auto snapshot = addresses.prepare_active_snapshot(*snapshot_source, *snapshot_destination, 65);
    physical_pages.copy_page(addresses.active_snapshot_tail_source(snapshot),
                             addresses.active_snapshot_tail_destination(snapshot),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_active_snapshot(std::move(snapshot), device.stream);
    const auto snapshot_destination_tail = addresses.logical_page(*snapshot_destination, 1);
    expect(addresses.active(*snapshot_destination) && !addresses.active(*snapshot_source) &&
               pages.active_address_references(snapshot_full) == 1 &&
               pages.active_address_references(snapshot_tail) == 0 &&
               pages.active_address_references(snapshot_destination_tail) == 1,
           "active KV snapshot transfers active ownership without double-counting shared pages");
    addresses.deactivate(*snapshot_destination);
    expect(pages.active_address_references(snapshot_full) == 0 &&
               pages.active_address_references(snapshot_destination_tail) == 0 &&
               addresses.release(*snapshot_destination) && addresses.release(*snapshot_source) &&
               pages.occupied() == 0,
           "active KV snapshot references close with both address spaces");

    const auto alternating = addresses.create_active(4, 0, {});
    expect(alternating.has_value(), "alternating Host release address allocation");
    addresses.ensure_mapped_to_tokens(*alternating, 193, device.stream);
    addresses.commit_frontier(*alternating, 193);
    addresses.deactivate(*alternating);
    const std::array alternating_pages{
        addresses.logical_page(*alternating, 0), addresses.logical_page(*alternating, 1),
        addresses.logical_page(*alternating, 2), addresses.logical_page(*alternating, 3)};
    auto alternating_backup = extents.prepare(pages, alternating_pages);
    expect(alternating_backup.has_value(), "alternating Host extent reservation");
    const auto alternating_sources = extents.device_sources(*alternating_backup);
    physical_pages.copy_to_host(alternating_sources, extents.writable_view(*alternating_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    const auto alternating_extent = extents.publish(std::move(*alternating_backup));
    const std::array alternating_release{alternating_pages[0], alternating_pages[2]};
    expect(extents.release_page_replicas(pages, alternating_release),
           "alternating Host page release transaction");
    expect(!extents.valid(alternating_extent) && !pages.host_resident(alternating_pages[0]) &&
               pages.host_resident(alternating_pages[1]) &&
               !pages.host_resident(alternating_pages[2]) &&
               pages.host_resident(alternating_pages[3]) &&
               pages.host_replica(alternating_pages[1]).extent !=
                   pages.host_replica(alternating_pages[3]).extent &&
               host_arena.occupied_bytes() == 2U * host_layout.page_stride,
           "one batch partitions alternating Host release and retained runs exactly once");
    const std::array alternating_retained{alternating_pages[1], alternating_pages[3]};
    expect(extents.release_page_replicas(pages, alternating_retained),
           "retained Host run release transaction");
    expect(host_arena.occupied_bytes() == 0 && addresses.release(*alternating) &&
               pages.occupied() == 0,
           "alternating Host extent partitions close without leaked descriptors");

    const auto shared = addresses.create_active(3, 0, {});
    expect(shared.has_value(), "shared-prefix source address allocation");
    addresses.ensure_mapped_to_tokens(*shared, 65, device.stream);
    addresses.commit_frontier(*shared, 65);
    addresses.set_checkpoint_requirement(*shared, 65);
    addresses.deactivate(*shared);
    const auto shared_full = addresses.logical_page(*shared, 0);
    const auto shared_tail = addresses.logical_page(*shared, 1);

    const auto branch_one = addresses.create_inactive();
    expect(branch_one.has_value(), "first shared-prefix branch address allocation");
    auto first_fork = addresses.prepare_prefix_fork(*shared, *branch_one, 65, 3, 1);
    expect(first_fork.needs_tail_copy() && pages.address_references(shared_full) == 1,
           "prefix fork remains unpublished while its tail copy is pending");
    physical_pages.copy_page(addresses.prefix_fork_tail_source(first_fork),
                             addresses.prefix_fork_tail_destination(first_fork),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_prefix_fork(std::move(first_fork), device.stream);
    const auto branch_one_tail = addresses.logical_page(*branch_one, 1);
    expect(addresses.logical_page(*branch_one, 0) == shared_full &&
               branch_one_tail != shared_tail && pages.address_references(shared_full) == 2 &&
               pages.address_references(shared_tail) == 1,
           "shared branch references full pages and publishes a private partial tail");
    addresses.ensure_mapped_to_tokens(*branch_one, 66, device.stream);
    addresses.commit_frontier(*branch_one, 66);
    expect(pages.committed_columns(shared_tail) == 1 &&
               pages.committed_columns(branch_one_tail) == 2,
           "private branch writes do not extend the shared partial tail");
    addresses.deactivate(*branch_one);
    addresses.destructive_truncate_inactive(*branch_one, 65);
    expect(addresses.committed_frontier(*branch_one) == 65 &&
               pages.committed_columns(branch_one_tail) == 1 &&
               pages.address_references(shared_full) == 2,
           "private suffix truncation retains shared full-prefix pages");

    const auto branch_two = addresses.create_inactive();
    expect(branch_two.has_value(), "second shared-prefix branch address allocation");
    auto second_fork = addresses.prepare_prefix_fork(*shared, *branch_two, 65, 3, 1);
    physical_pages.copy_page(addresses.prefix_fork_tail_source(second_fork),
                             addresses.prefix_fork_tail_destination(second_fork),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_prefix_fork(std::move(second_fork), device.stream);
    const auto branch_two_tail = addresses.logical_page(*branch_two, 1);
    expect(branch_two_tail != shared_tail && branch_two_tail != branch_one_tail &&
               pages.address_references(shared_full) == 3,
           "independent shared branches own distinct partial tails and one shared full page");
    addresses.deactivate(*branch_two);
    expect(addresses.release(*branch_one) && pages.address_references(shared_full) == 2 &&
               addresses.release(*branch_two) && pages.address_references(shared_full) == 1 &&
               addresses.release(*shared) && pages.occupied() == 0 &&
               physical_pages.allocated_pages() == 0,
           "shared full-page occupancy survives until its final address reference releases");

    const auto mixed_source = addresses.create_active(4, 0, {});
    expect(mixed_source.has_value(), "mixed snapshot retained-prefix source allocation");
    addresses.ensure_mapped_to_tokens(*mixed_source, 65, device.stream);
    addresses.commit_frontier(*mixed_source, 65);
    addresses.set_checkpoint_requirement(*mixed_source, 65);
    addresses.deactivate(*mixed_source);
    const auto mixed_shared_full = addresses.logical_page(*mixed_source, 0);

    const auto mixed_active = addresses.create_inactive();
    expect(mixed_active.has_value(), "mixed snapshot active branch allocation");
    auto mixed_fork = addresses.prepare_prefix_fork(*mixed_source, *mixed_active, 65, 4, 0);
    physical_pages.copy_page(addresses.prefix_fork_tail_source(mixed_fork),
                             addresses.prefix_fork_tail_destination(mixed_fork),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_prefix_fork(std::move(mixed_fork), device.stream);
    addresses.ensure_mapped_to_tokens(*mixed_active, 130, device.stream);
    addresses.commit_frontier(*mixed_active, 130);
    const auto mixed_mutable_full = addresses.logical_page(*mixed_active, 1);
    const auto mixed_tail         = addresses.logical_page(*mixed_active, 2);
    const store::KVActiveSnapshotShape first_shape =
        addresses.active_snapshot_shape(*mixed_active, 130);
    expect(first_shape.full_pages == 2 && first_shape.immutable_full_pages == 1 &&
               first_shape.unique_full_pages == 1 && first_shape.tail_columns == 2 &&
               first_shape.copied_pages() == 1,
           "mixed snapshot analysis distinguishes aliased prefix, mutable suffix, and tail");

    const auto aborted_destination = addresses.create_inactive();
    expect(aborted_destination.has_value(), "mixed snapshot abort destination allocation");
    {
        auto aborted = addresses.prepare_active_snapshot(*mixed_active, *aborted_destination, 130);
        expect(pages.source_pins(mixed_shared_full) == 1 &&
                   pages.source_pins(mixed_mutable_full) == 1 && pages.source_pins(mixed_tail) == 1,
               "mixed snapshot preparation pins every source ownership class");
        addresses.abort_active_snapshot(aborted);
    }
    expect(addresses.active(*mixed_active) && pages.source_pins(mixed_shared_full) == 0 &&
               pages.source_pins(mixed_mutable_full) == 0 && pages.source_pins(mixed_tail) == 0 &&
               pages.writer_references(mixed_shared_full) == 0 &&
               pages.writer_references(mixed_mutable_full) == 1 &&
               pages.writer_references(mixed_tail) == 1 && addresses.release(*aborted_destination),
           "aborted mixed snapshot restores pins without changing page ownership");

    const auto first_snapshot_active = addresses.create_inactive();
    expect(first_snapshot_active.has_value(), "mixed snapshot destination allocation");
    auto first_mixed_snapshot =
        addresses.prepare_active_snapshot(*mixed_active, *first_snapshot_active, 130);
    physical_pages.copy_page(addresses.active_snapshot_tail_source(first_mixed_snapshot),
                             addresses.active_snapshot_tail_destination(first_mixed_snapshot),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_active_snapshot(std::move(first_mixed_snapshot), device.stream);
    const auto first_snapshot_tail = addresses.logical_page(*first_snapshot_active, 2);
    expect(
        !addresses.active(*mixed_active) && addresses.active(*first_snapshot_active) &&
            addresses.logical_page(*first_snapshot_active, 0) == mixed_shared_full &&
            addresses.logical_page(*first_snapshot_active, 1) == mixed_mutable_full &&
            first_snapshot_tail != mixed_tail && pages.address_references(mixed_shared_full) == 3 &&
            pages.address_references(mixed_mutable_full) == 2 &&
            pages.writer_references(mixed_shared_full) == 0 &&
            pages.writer_references(mixed_mutable_full) == 0 &&
            pages.writer_references(mixed_tail) == 0 &&
            pages.writer_references(first_snapshot_tail) == 1,
        "mixed snapshot reuses immutable full pages, freezes mutable full pages, and copies tail");

    addresses.ensure_mapped_to_tokens(*first_snapshot_active, 192, device.stream);
    addresses.commit_frontier(*first_snapshot_active, 192);
    const store::KVActiveSnapshotShape aligned_shape =
        addresses.active_snapshot_shape(*first_snapshot_active, 192);
    expect(aligned_shape.full_pages == 3 && aligned_shape.immutable_full_pages == 2 &&
               aligned_shape.unique_full_pages == 1 && aligned_shape.tail_columns == 0 &&
               aligned_shape.copied_pages() == 0,
           "repeated aligned snapshot analysis preserves the immutable-to-mutable boundary");
    const auto aligned_active = addresses.create_inactive();
    expect(aligned_active.has_value(), "aligned mixed snapshot destination allocation");
    auto aligned_snapshot =
        addresses.prepare_active_snapshot(*first_snapshot_active, *aligned_active, 192);
    expect(!aligned_snapshot.needs_tail_copy(), "aligned mixed snapshot requires no KV copy");
    addresses.commit_active_snapshot(std::move(aligned_snapshot), device.stream);
    addresses.ensure_mapped_to_tokens(*aligned_active, 193, device.stream);
    addresses.commit_frontier(*aligned_active, 193);
    expect(addresses.active(*aligned_active) && addresses.mapped_pages(*aligned_active) == 4 &&
               pages.writer_references(addresses.logical_page(*aligned_active, 3)) == 1,
           "aligned snapshot continuation materializes a new mutable suffix page");

    addresses.deactivate(*aligned_active);
    expect(addresses.release(*aligned_active) && addresses.release(*first_snapshot_active) &&
               addresses.release(*mixed_active) && addresses.release(*mixed_source) &&
               pages.occupied() == 0 && physical_pages.allocated_pages() == 0,
           "repeated mixed snapshot ownership closes without leaked logical or physical pages");

    const auto filler = addresses.create_active(4, 0, {});
    expect(filler.has_value(), "full-capacity staged-fork filler allocation");
    addresses.ensure_mapped_to_tokens(*filler, 193, device.stream);
    addresses.commit_frontier(*filler, 193);
    addresses.set_checkpoint_requirement(*filler, 193);
    addresses.deactivate(*filler);

    const auto retained = addresses.create_active(4, 0, {});
    expect(retained.has_value(), "full-capacity retained source allocation");
    addresses.ensure_mapped_to_tokens(*retained, 65, device.stream);
    addresses.commit_frontier(*retained, 65);
    addresses.set_checkpoint_requirement(*retained, 65);
    addresses.deactivate(*retained);
    const auto staged_destination = addresses.create_inactive();
    expect(staged_destination.has_value(), "full-capacity staged-fork destination allocation");
    expect(physical_pages.allocated_pages() == 6 && physical_pages.available_pages() == 2,
           "full-capacity staged-fork fixture leaves only the transient tail headroom");

    bool ordinary_fork_rejected = false;
    try {
        auto ordinary = addresses.prepare_prefix_fork(*retained, *staged_destination, 65, 4, 1);
        (void)ordinary;
    } catch (const std::bad_alloc&) { ordinary_fork_rejected = true; }
    expect(ordinary_fork_rejected,
           "ordinary retained prefix fork cannot reserve the one-page-over capacity shape");

    auto staged = addresses.prepare_prefix_fork(*retained, *staged_destination, 65, 4, 1, true);
    const auto retained_tail = addresses.prefix_fork_tail_logical_source(staged);
    physical_pages.copy_page(addresses.prefix_fork_tail_source(staged),
                             addresses.prefix_fork_tail_destination(staged),
                             device.transfer_stream);
    const std::array retained_tail_membership{retained_tail};
    auto retained_tail_backup = extents.prepare(pages, retained_tail_membership);
    expect(retained_tail_backup.has_value(), "retained tail Host backup reservation");
    const auto retained_tail_sources = extents.device_sources(*retained_tail_backup);
    physical_pages.copy_to_host(retained_tail_sources, extents.writable_view(*retained_tail_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    (void)extents.publish(std::move(*retained_tail_backup));
    addresses.settle_prefix_fork_tail_source(staged);
    expect(pages.drop_device_replica(retained_tail),
           "retained tail Device replica releases after both copies complete");
    addresses.complete_prefix_fork_after_tail_release(staged);
    addresses.commit_prefix_fork(std::move(staged), device.stream);
    expect(!pages.device_resident(retained_tail) && pages.host_resident(retained_tail) &&
               addresses.entitlement(*staged_destination) == 4 &&
               physical_pages.allocated_pages() == 6 && physical_pages.reserved_pages() == 2,
           "staged retained fork transfers the old tail capacity to the active entitlement");

    addresses.deactivate(*staged_destination);
    expect(addresses.release(*staged_destination) && addresses.release(*retained) &&
               addresses.release(*filler) &&
               extents.release_unreferenced() == host_layout.page_stride && pages.occupied() == 0 &&
               physical_pages.allocated_pages() == 0 && physical_pages.reserved_pages() == 0,
           "staged retained fork closes Device and Host ownership without leaks");
}

// Engine recovery rebuilds the context stores when a failed owner release leaves objects behind.
// That is only sound if abandoning a store with live objects returns every Device page, growth
// reservation, execution row and Host KV allocation to its pool.
// raise_pages over a host tier: pages take the device pages of address spaces that do not run, then
// recent ones those of the oldest but the first; contents and tables follow.
void test_tier_exchange(ninfer::DeviceContext& device) {
    ninfer::LayoutBuilder builder;
    ninfer::DeviceKVPagePoolSpec page_spec{
        .page_group_count = 8,
        .geometry =
            {
                .page_tokens        = static_cast<std::uint32_t>(ninfer::kPagedKVPageSize),
                .device_plane_order = ninfer::PagedKVPlaneOrder::PageMajor,
                .planes = {{.dtype = ninfer::DType::BF16, .leading_extent = 8, .head_extent = 2},
                           {.dtype = ninfer::DType::I8, .leading_extent = 4, .head_extent = 1}},
            },
    };
    const ninfer::DeviceKVPagePoolLayout page_layout =
        ninfer::plan_device_kv_page_pool(builder, page_spec);
    const ninfer::KVExecutionTableLayout table_layout =
        ninfer::plan_kv_execution_tables(builder, {.logical_page_capacity = 7, .table_rows = 2});
    ninfer::DeviceArena arena(builder.finish(256));
    const ninfer::DeviceSpan backing{arena.base(), arena.capacity()};
    ninfer::DeviceKVPagePool physical_pages(backing, page_layout);
    physical_pages.set_host_tier(4);
    ninfer::KVExecutionTablePool physical_tables(backing, table_layout, physical_pages);
    store::LogicalKVPageStore pages(physical_pages, physical_pages.capacity_pages());
    store::KVAddressSpaceStore addresses(pages, physical_tables, 4, 7);

    const auto idle = addresses.create_active(1, 0, {});
    expect(idle.has_value(), "tier exchange idle address");
    addresses.ensure_mapped_to_tokens(*idle, 64, device.stream);
    addresses.commit_frontier(*idle, 64);
    addresses.deactivate(*idle);
    const auto running = addresses.create_active(7, 0, {});
    expect(running.has_value(), "tier exchange running address");
    addresses.ensure_mapped_to_tokens(*running, 6 * 64, device.stream);
    addresses.commit_frontier(*running, 6 * 64);
    device.synchronize();
    const std::int32_t row = addresses.bound_row(*running);
    expect(read_block_table(physical_tables, row, 6) ==
               std::vector<std::int32_t>({1, 2, 3, 4, 5, 6}),
           "a new address takes the device's pages before the tier's");

    // Every page carries its own byte: 1 to 6 for the running pages, 9 for the idle one.
    const auto page_bytes = [&](std::size_t plane) {
        return page_layout.planes[plane].storage.region.bytes / 8;
    };
    const auto page_address = [&](std::size_t plane, std::int32_t page) {
        return static_cast<unsigned char*>(arena.base()) +
               page_layout.planes[plane].storage.region.offset +
               page_bytes(plane) * static_cast<std::size_t>(page);
    };
    for (std::int32_t page = 0; page < 7; ++page) {
        for (std::size_t plane = 0; plane < 2; ++plane) {
            CUDA_CHECK(
                cudaMemset(page_address(plane, page), page == 0 ? 9 : page, page_bytes(plane)));
        }
    }
    const auto holds = [&](std::int32_t page, unsigned char value) {
        for (std::size_t plane = 0; plane < 2; ++plane) {
            std::vector<unsigned char> bytes(page_bytes(plane));
            CUDA_CHECK(cudaMemcpy(bytes.data(), page_address(plane, page), bytes.size(),
                                  cudaMemcpyDeviceToHost));
            for (const unsigned char byte : bytes) {
                if (byte != value) { return false; }
            }
        }
        return true;
    };
    const auto check = [&](const std::vector<std::int32_t>& expected, std::string_view message) {
        device.synchronize();
        expect(read_block_table(physical_tables, row, 6) == expected, message);
        for (std::size_t page = 0; page < expected.size(); ++page) {
            expect(holds(expected[page], static_cast<unsigned char>(page + 1)),
                   "a page's content did not follow its table entry");
        }
        expect(physical_pages.allocated_pages() == 7,
               "a tier exchange changed the number of allocated pages");
    };

    constexpr std::uint32_t kAll = 7;
    addresses.raise_pages(*running, 0, 3, device.stream);
    check({1, 2, 3, 4, 5, 6}, "raising pages the device holds moved something");
    addresses.raise_pages(*running, 0, 4, device.stream);
    check({1, 2, 3, 0, 5, 6}, "a page did not take an idle address's place");
    expect(holds(7, 9), "the idle page's content did not move to the tier");
    addresses.raise_pages(*running, 0, kAll, device.stream);
    check({1, 2, 3, 0, 5, 6}, "a page took the place of one that is read as well");
    addresses.raise_pages(*running, 4, kAll, device.stream);
    check({1, 4, 5, 0, 2, 3}, "the recent pages did not take the oldest pages' places");
    addresses.raise_pages(*running, 4, kAll, device.stream);
    check({1, 4, 5, 0, 2, 3}, "raising pages the device holds moved something");
    // The running address's last page takes the pool's last free one, so nothing can move.
    addresses.ensure_mapped_to_tokens(*running, 7 * 64, device.stream);
    addresses.raise_pages(*running, 6, kAll, device.stream);
    device.synchronize();
    expect(read_block_table(physical_tables, row, 7) ==
               std::vector<std::int32_t>({1, 4, 5, 0, 2, 3, 6}),
           "a pool without a free page moved something");
    // Two pages go: one of the device's, which the oldest page of the tier takes, and one of the
    // tier's.
    addresses.destructive_truncate(*running, 5 * 64);
    addresses.raise_pages(*running, 0, kAll, device.stream);
    device.synchronize();
    expect(read_block_table(physical_tables, row, 5) == std::vector<std::int32_t>({1, 3, 5, 0, 2}),
           "a page did not take a free device page");
    expect(holds(3, 2) && holds(5, 3), "a raised page's content did not follow it");
    expect(physical_pages.allocated_pages() == 6, "a raised page kept its place in the tier");
}

// A reply over a host tier takes the device pages of a prompt that still runs, newest first, but
// neither its first page nor one that the reply maps itself; every page's content follows it, also
// where the tier has room for one page at a time.
void test_yielding_prompt(ninfer::DeviceContext& device) {
    constexpr std::uint32_t kPages = 9;
    ninfer::LayoutBuilder builder;
    const q36::DecoderStateLayout layout =
        q36::plan_decoder_state(builder, {.full_attention_layers     = 1,
                                          .capacity                  = 6 * 64,
                                          .kv_heads                  = 2,
                                          .attention_head_dim        = 256,
                                          .kv_table_rows             = 2,
                                          .text_physical_page_groups = kPages});
    ninfer::DeviceArena arena(builder.finish(256));
    q36::PagedKVCache cache(ninfer::DeviceSpan{arena.base(), arena.capacity()}, layout.text_kv);
    ninfer::DeviceKVPagePool& pool = cache.page_pool();
    pool.set_host_tier(5);
    store::LogicalKVPageStore pages(pool, pool.capacity_pages());
    store::KVAddressSpaceStore addresses(pages, cache.execution_tables(), 4, 6);

    const auto prefix = addresses.create_active(1, 0, {});
    addresses.ensure_mapped_to_tokens(*prefix, 64, device.stream);
    addresses.commit_frontier(*prefix, 64);
    addresses.set_checkpoint_requirement(*prefix, 64);
    addresses.deactivate(*prefix);
    std::array<store::KVAddressSpaceHandle, 2> running{};
    constexpr std::array<std::uint32_t, 2> kMapped{5, 4};
    for (std::size_t at = 0; at < running.size(); ++at) {
        running[at] = *addresses.create_inactive();
        addresses.commit_prefix_fork(addresses.prepare_prefix_fork(*prefix, running[at], 64,
                                                                   kMapped[at],
                                                                   static_cast<std::int32_t>(at)),
                                     device.stream);
        addresses.ensure_mapped_to_tokens(running[at], kMapped[at] * 64, device.stream);
    }
    using Table      = std::vector<std::int32_t>;
    const auto table = [&](std::size_t at) {
        device.synchronize();
        return read_block_table(cache.execution_tables(), addresses.bound_row(running[at]),
                                kMapped[at]);
    };
    expect(table(0) == Table({0, 1, 2, 3, 4}) && table(1) == Table({0, 5, 6, 7}),
           "the prompt's pages do not come before the reply's");
    const auto page_at = [&](std::size_t plane, std::int32_t physical) {
        const ninfer::Tensor& storage = pool.plane(plane);
        return static_cast<std::byte*>(storage.data) + storage.nb[3] * physical;
    };
    for (std::int32_t physical = 0; physical < 8; ++physical) {
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            CUDA_CHECK(cudaMemsetAsync(page_at(plane, physical), 1 + physical,
                                       static_cast<std::size_t>(pool.plane(plane).nb[3]),
                                       device.stream));
        }
    }
    const std::array yielding{running[0]};
    addresses.raise_pages(running[1], 0, 6, device.stream, yielding);
    const Table prompt = table(0), reply = table(1);
    expect(prompt == Table({0, 1, 8, 5, 6}) && reply == Table({0, 2, 3, 4}),
           "a reply did not take the running prompt's newest device pages");
    expect(pool.allocated_pages() == 8, "a tier exchange changed the number of allocated pages");
    const auto holds = [&](std::int32_t physical, std::int32_t before) {
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            std::vector<unsigned char> bytes(static_cast<std::size_t>(pool.plane(plane).nb[3]));
            CUDA_CHECK(cudaMemcpyAsync(bytes.data(), page_at(plane, physical), bytes.size(),
                                       cudaMemcpyDeviceToHost, device.stream));
            device.synchronize();
            if (!std::ranges::all_of(bytes,
                                     [&](unsigned char byte) { return byte == 1 + before; })) {
                return false;
            }
        }
        return true;
    };
    for (std::int32_t index = 0; index < 5; ++index) {
        expect(holds(prompt[index], index), "a yielding page's content did not follow it");
    }
    for (std::int32_t index = 1; index < 4; ++index) {
        expect(holds(reply[index], 4 + index), "a raised page's content did not follow it");
    }
    expect(addresses.host_pages(running[0], 5 * 64) == 3 &&
               addresses.host_pages(running[0], 2 * 64) == 0 &&
               addresses.host_pages(running[1], 4 * 64) == 0,
           "the count of host pages is wrong");
    // Without a prompt that yields, a reply leaves the other sequence's pages alone.
    addresses.raise_pages(running[0], 0, 6, device.stream);
    expect(table(0) == prompt && table(1) == reply, "a page took the place of a running reply's");
}

// Two running conversations share a prefix; the page index of --kv-recall follows every page. Each
// record must equal one built afresh from what the page holds.
void test_shared_exchange_and_recall_index(ninfer::DeviceContext& device) {
    constexpr std::int32_t kHeads      = 2;
    constexpr std::uint32_t kPages     = 10;
    constexpr std::uint32_t kLayers    = 2;
    constexpr std::size_t kRecordBytes = ninfer::ops::kv_recall_page_bytes(kHeads);
    // The rest of a record is padding that no build writes.
    constexpr std::size_t kUsedBytes = std::size_t(kHeads) * ninfer::ops::kKvRecallRows *
                                       (ninfer::ops::kKvRecallWidth + sizeof(float));
    ninfer::LayoutBuilder builder;
    const q36::DecoderStateLayout layout =
        q36::plan_decoder_state(builder, {.full_attention_layers     = kLayers,
                                          .capacity                  = 6 * 64,
                                          .kv_heads                  = kHeads,
                                          .attention_head_dim        = 256,
                                          .kv_table_rows             = 2,
                                          .text_physical_page_groups = kPages});
    ninfer::DeviceArena arena(builder.finish(256));
    q36::PagedKVCache cache(ninfer::DeviceSpan{arena.base(), arena.capacity()}, layout.text_kv);
    cache.page_pool().set_host_tier(5);
    store::LogicalKVPageStore pages(cache.page_pool(), cache.page_pool().capacity_pages());
    store::KVAddressSpaceStore addresses(pages, cache.execution_tables(), 4, 6);

    ninfer::DeviceArena index_arena(3 * kRecordBytes * kPages * kLayers + 4096);
    const auto index = index_arena.alloc(
        ninfer::DType::U8, {static_cast<std::int32_t>(kRecordBytes), kPages, kLayers});
    const auto fresh =
        index_arena.alloc(ninfer::DType::U8, {static_cast<std::int32_t>(kRecordBytes), kPages, 1});
    const auto build_pages = index_arena.alloc(ninfer::DType::I32, {64});
    store::KvRecallStore recall(index, build_pages, {.select_pages = 1, .recent_pages = 1});

    const auto prefix = addresses.create_active(2, 0, {});
    addresses.ensure_mapped_to_tokens(*prefix, 128, device.stream);
    addresses.commit_frontier(*prefix, 128);
    addresses.set_checkpoint_requirement(*prefix, 128);
    addresses.deactivate(*prefix);
    std::array<store::KVAddressSpaceHandle, 2> running{};
    for (std::size_t at = 0; at < running.size(); ++at) {
        running[at] = *addresses.create_inactive();
        addresses.commit_prefix_fork(addresses.prepare_prefix_fork(*prefix, running[at], 128, 4,
                                                                   static_cast<std::int32_t>(at)),
                                     device.stream);
        addresses.ensure_mapped_to_tokens(running[at], 256, device.stream);
        addresses.commit_frontier(running[at], 256);
    }
    const auto table = [&](std::size_t at) {
        device.synchronize();
        return read_block_table(cache.execution_tables(), addresses.bound_row(running[at]), 4);
    };
    using Table = std::vector<std::int32_t>;
    expect(table(0) == Table({0, 1, 2, 3}) && table(1) == Table({0, 1, 4, 5}),
           "two conversations map their shared prefix");

    // Keys of a page: a value of its own in every layer, so a record of another page shows.
    const auto fill = [&](std::int32_t physical, std::int32_t value) {
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            const ninfer::Tensor keys = cache.batch_layer_view(layer).k_pages.slice(3, physical, 1);
            std::vector<std::uint16_t> words(keys.bytes() / 2);
            for (std::size_t i = 0; i < words.size(); ++i) {
                words[i] = static_cast<std::uint16_t>(
                    0x3c00 + (i * 7 + static_cast<std::size_t>(value) * 37 + layer * 11) % 400);
            }
            // On the stream of the builds: a plain copy may still be under way when it returns.
            CUDA_CHECK(cudaMemcpyAsync(keys.data, words.data(), keys.bytes(),
                                       cudaMemcpyHostToDevice, device.stream));
            device.synchronize();
        }
    };
    for (std::int32_t physical = 0; physical < 6; ++physical) { fill(physical, physical); }
    const auto current = [&](std::string_view message) {
        for (std::size_t at = 0; at < running.size(); ++at) {
            recall.require(addresses, running[at], cache.page_pool(), 4);
        }
        recall.build(cache, device.stream);
        device.synchronize();
        for (std::size_t at = 0; at < running.size(); ++at) {
            const Table mapped   = table(at);
            ninfer::Tensor named = build_pages.slice(0, 0, 4);
            for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
                CUDA_CHECK(cudaMemcpyAsync(named.data, mapped.data(), named.bytes(),
                                           cudaMemcpyHostToDevice, device.stream));
                ninfer::ops::kv_recall_build(cache.batch_layer_view(layer), named,
                                             static_cast<std::uint8_t*>(fresh.data), device.stream);
                device.synchronize();
                for (const std::int32_t physical : mapped) {
                    std::vector<std::uint8_t> got(kUsedBytes), expected(kUsedBytes);
                    CUDA_CHECK(cudaMemcpy(got.data(),
                                          recall.view().layer(layer) +
                                              kRecordBytes * static_cast<std::size_t>(physical),
                                          kUsedBytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(expected.data(),
                                          static_cast<std::uint8_t*>(fresh.data) +
                                              kRecordBytes * static_cast<std::size_t>(physical),
                                          kUsedBytes, cudaMemcpyDeviceToHost));
                    expect(got == expected, message);
                }
            }
        }
    };
    current("a first record differs from its page");

    // The second conversation's newest page lies in the tier (physical 5). It trades with the
    // prefix's second page, which both conversations map: both tables follow. A page that a copy
    // reads stays.
    const auto shared = addresses.logical_page(running[1], 1);
    const auto third  = addresses.logical_page(running[1], 2);
    pages.pin_source(shared);
    pages.pin_source(third);
    addresses.raise_pages(running[1], 3, 4, device.stream);
    expect(table(0) == Table({0, 1, 2, 3}) && table(1) == Table({0, 1, 4, 5}),
           "a page under a copy changed its place");
    pages.unpin_source(shared);
    pages.unpin_source(third);
    addresses.raise_pages(running[1], 3, 4, device.stream);
    const Table first = table(0), second = table(1);
    expect(second[3] == 1 && second[1] >= 5 && second[0] == 0 && second[2] == 4,
           "the newest page did not take the shared page's place");
    expect(first == Table({0, second[1], 2, 3}),
           "the other conversation's table did not follow the shared page");
    current("a record did not follow an exchange");

    // A page that is cut off and written again, and one that another conversation's page replaces.
    addresses.destructive_truncate(running[0], 192);
    addresses.ensure_mapped_to_tokens(running[0], 256, device.stream);
    addresses.commit_frontier(running[0], 256);
    fill(table(0)[3], 17);
    current("a record outlived its page's content");
    recall.reset();
    fill(table(0)[2], 23);
    current("a record outlived a reset");
}

// A prompt over a pool with a host tier: a pass's views show the prompt's pages at their shadow
// addresses with the contents they hold at home, what the pass writes there reaches them after the
// layer, and the window's pages serve as KV pages before and after.
void test_prompt_window(ninfer::DeviceContext& device) {
    const std::size_t granule = ninfer::EvictableKVPool::device_granularity(device);
    if (granule == 0) { return; }
    constexpr std::uint32_t kPages = 1280, kHost = 640, kLayers = 4, kPrefix = 8, kPrompt = 1000;
    constexpr auto kDevice = static_cast<std::int32_t>(kPages - kHost);
    ninfer::LayoutBuilder builder;
    const q36::DecoderStateLayout layout =
        q36::plan_decoder_state(builder, {.full_attention_layers = kLayers,
                                          .capacity              = kPages * 64,
                                          .kv_heads              = 2,
                                          .attention_head_dim    = 256,
                                          .kv_storage    = ninfer::KvCacheStorage::Int8Group64,
                                          .kv_table_rows = 2,
                                          .text_physical_page_groups = kPages});
    const std::size_t bytes = builder.finish(256);
    std::vector<std::size_t> host_granules;
    std::size_t prefix_bytes = 0;
    for (const ninfer::DeviceKVPlaneLayout& plane : layout.text_kv.pages.planes) {
        const std::size_t page = plane.storage.region.bytes / kPages;
        const std::size_t end  = plane.storage.region.offset + kPages * page;
        prefix_bytes           = std::max(prefix_bytes, end);
        for (std::size_t at = (end - kHost * page + granule - 1) / granule; at < end / granule;
             ++at) {
            host_granules.push_back(at);
        }
    }
    const store::KvPromptWindowPlan plan =
        store::plan_kv_prompt_window(layout.text_kv, kHost, host_granules, granule);
    const auto window_begin = static_cast<std::int32_t>(plan.first_page);
    expect(plan.pages != 0 && plan.pages <= (kPages - kHost) / 2 &&
               plan.first_page + plan.pages == kPages - kHost,
           "the prompt window is not the end of the device's pages");
    expect(
        std::ranges::any_of(plan.shadow_granules,
                            [](std::size_t at) { return at != ninfer::EvictableKVPool::kInPlace; }),
        "the prompt window holds no host page");
    expect(store::plan_kv_prompt_window(layout.text_kv, 0, {}, granule).pages == 0,
           "a pool without a tier has a prompt window");
    ninfer::EvictableKVPool arena(device, {.arena_bytes           = bytes,
                                           .lendable_prefix_bytes = prefix_bytes,
                                           .host_granules         = host_granules,
                                           .shadow_granules       = plan.shadow_granules});
    q36::PagedKVCache cache(arena.arena(), layout.text_kv);
    ninfer::DeviceKVPagePool& pool = cache.page_pool();
    pool.set_host_tier(static_cast<std::uint32_t>(kDevice));
    store::LogicalKVPageStore pages(pool, pool.capacity_pages());
    store::KVAddressSpaceStore addresses(pages, cache.execution_tables(), 4, kPages);
    store::KvPromptWindow window(cache, plan, arena.shadow_offset());

    // Two conversations over one prefix: a long prompt that outgrows the device and a short one.
    const auto prefix = addresses.create_active(kPrefix, 0, {});
    addresses.ensure_mapped_to_tokens(*prefix, kPrefix * 64, device.stream);
    addresses.commit_frontier(*prefix, kPrefix * 64);
    addresses.set_checkpoint_requirement(*prefix, kPrefix * 64);
    addresses.deactivate(*prefix);
    const auto fork = [&](std::uint32_t capacity, std::int32_t row) {
        const store::KVAddressSpaceHandle address = *addresses.create_inactive();
        addresses.commit_prefix_fork(
            addresses.prepare_prefix_fork(*prefix, address, kPrefix * 64, capacity, row),
            device.stream);
        return address;
    };
    const store::KVAddressSpaceHandle prompt = fork(kPrompt, 0);
    const store::KVAddressSpaceHandle other  = fork(kPrefix + 4, 1);
    constexpr std::uint32_t kBegin = 900 * 64 + 17, kEnd = 940 * 64, kFirst = kBegin / 64;
    addresses.ensure_mapped_to_tokens(prompt, kEnd, device.stream);
    addresses.ensure_mapped_to_tokens(other, (kPrefix + 4) * 64, device.stream);
    addresses.ensure_mapped_to_tokens(prompt, kPrompt * 64, device.stream);
    const auto table = [&](store::KVAddressSpaceHandle address, std::size_t count) {
        device.synchronize();
        return read_block_table(cache.execution_tables(), addresses.bound_row(address), count);
    };

    // Every page of every plane carries a byte of its own.
    const auto value = [](std::size_t plane, std::uint32_t logical) {
        return static_cast<int>((logical * 7 + plane * 31 + 1) % 251);
    };
    const auto page_at = [&](std::size_t plane, std::int32_t physical) {
        const ninfer::Tensor& storage = pool.plane(plane);
        return static_cast<std::byte*>(storage.data) + storage.nb[3] * physical;
    };
    const auto page_bytes = [&](std::size_t plane) {
        return static_cast<std::size_t>(pool.plane(plane).nb[3]);
    };
    // Bytes [first, last) of a page hold one value.
    const auto holds = [&](const std::byte* page, std::size_t first, std::size_t last, int byte) {
        std::vector<unsigned char> got(last - first);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), page + first, got.size(), cudaMemcpyDeviceToHost,
                                   device.stream));
        device.synchronize();
        return std::ranges::all_of(got, [&](unsigned char at) { return at == byte; });
    };
    const auto fill = [&](std::byte* page, std::size_t first, std::size_t last, int byte) {
        CUDA_CHECK(cudaMemsetAsync(page + first, byte, last - first, device.stream));
    };
    std::vector<std::int32_t> mapped = table(prompt, kPrompt);
    expect(mapped.front() == 0 && mapped.back() >= kDevice,
           "the prompt takes the device's pages before the tier's");
    for (std::uint32_t logical = 0; logical < kPrompt; ++logical) {
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            fill(page_at(plane, mapped[logical]), 0, page_bytes(plane), value(plane, logical));
        }
    }

    // A pass whose pages the device holds needs no window; one that reads the tier opens it, but
    // not while pages must keep their places, and not while a page of the window may not move.
    using Part = store::KvPromptWindow::Part;
    const std::array on_device{Part{.address = prompt, .begin = 0, .end = 2048}};
    const std::array over_tier{
        Part{.address = prompt, .begin = kBegin, .end = kEnd},
        Part{.address = other, .begin = kPrefix * 64, .end = (kPrefix + 4) * 64}};
    const auto pass = [&](std::span<const Part> parts, bool may_move) {
        return window.pass(addresses, parts, may_move, device.stream);
    };
    expect(pass(on_device, true) == nullptr && !window.is_open(),
           "a pass on the device opened the prompt window");
    expect(pass(over_tier, false) == nullptr && !window.is_open(),
           "the prompt window moved pages that must keep their places");
    const auto in_window = std::ranges::find(mapped, window_begin) - mapped.begin();
    const auto pinned    = addresses.logical_page(prompt, static_cast<std::uint32_t>(in_window));
    pages.pin_source(pinned);
    expect(pass(over_tier, true) == nullptr && !window.is_open() &&
               table(prompt, kPrompt) == mapped,
           "the prompt window moved a page under a copy");
    pages.unpin_source(pinned);
    expect(window.missing_pages(addresses, over_tier) == 0, "the prompt window lacks free pages");
    const std::uint32_t allocated = pool.allocated_pages();
    const q36::KvPromptPages* const chunk = pass(over_tier, true);
    expect(chunk != nullptr && window.is_open(), "a pass over the tier has no prompt window");
    if (chunk == nullptr) { return; }
    mapped                                 = table(prompt, kPrompt);
    const std::vector<std::int32_t> beside = table(other, kPrefix + 4);
    expect(
        std::ranges::none_of(
            mapped, [&](std::int32_t page) { return page >= window_begin && page < kDevice; }) &&
            pool.allocated_pages() == allocated &&
            std::ranges::equal(std::span(mapped).first(kPrefix), std::span(beside).first(kPrefix)),
        "the prompt window's pages still hold a conversation");
    bool moved = true, shown = true, partial = true, apart = true, stored = true, kept = true;
    for (std::uint32_t logical = 0; logical < kPrompt; logical += 9) {
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            moved = moved && holds(page_at(plane, mapped[logical]), 0, page_bytes(plane),
                                   value(plane, logical));
        }
    }
    expect(moved, "a page's content did not leave the prompt window with it");
    const std::size_t kinds = pool.plane_count() / kLayers;
    std::size_t held_planes = 0;
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        ninfer::PagedKVBatchLayerView view = cache.batch_layer_view(layer);
        const auto* const home             = static_cast<const std::byte*>(view.v_pages.data);
        chunk->redirect(view);
        expect(static_cast<const std::byte*>(view.v_pages.data) == home + arena.shadow_offset() &&
                   view.k_pages.data != nullptr && view.k_scale_pages.data != nullptr,
               "a pass's view does not name the shadow");
        chunk->load(layer, device.stream);
        for (std::size_t plane = layer * kinds; plane < (layer + 1) * kinds; ++plane) {
            const auto at = [&](std::uint32_t logical) {
                return page_at(plane, mapped[logical]) + chunk->shadow;
            };
            for (std::uint32_t logical = 0; logical < kFirst; logical += 7) {
                shown = shown && holds(at(logical), 0, page_bytes(plane), value(plane, logical));
            }
            // The page the pass continues keeps its first rows.
            const std::size_t old = page_bytes(plane) / 4;
            partial = partial && holds(at(kFirst), 0, page_bytes(plane), value(plane, kFirst));
            for (std::uint32_t logical = kFirst; logical < kEnd / 64; ++logical) {
                fill(at(logical), logical == kFirst ? old : 0, page_bytes(plane),
                     value(plane, logical) ^ 0xff);
            }
            // A page the window holds changes at home only when the layer's rows go back; the
            // scales are too small for a granule of their own and stay on the device.
            constexpr std::uint32_t kInside = 920;
            const std::size_t first = static_cast<std::size_t>(mapped[kInside]) * page_bytes(plane);
            if (plan.held[plane].begin <= first &&
                plan.held[plane].end >= first + page_bytes(plane)) {
                ++held_planes;
                apart = apart && holds(page_at(plane, mapped[kInside]), 0, page_bytes(plane),
                                       value(plane, kInside));
            }
        }
        chunk->store(layer, device.stream);
        for (std::size_t plane = layer * kinds; plane < (layer + 1) * kinds; ++plane) {
            const std::size_t old = page_bytes(plane) / 4;
            partial = partial &&
                      holds(page_at(plane, mapped[kFirst]), 0, old, value(plane, kFirst)) &&
                      holds(page_at(plane, mapped[kFirst]), old, page_bytes(plane),
                            value(plane, kFirst) ^ 0xff);
        }
    }
    expect(shown, "a pass does not see its pages in the prompt window");
    expect(partial, "a pass lost rows of the page it continues");
    expect(apart && held_planes >= std::size_t{2} * kLayers, "a pass wrote host pages in place");
    for (std::uint32_t logical = 0; logical < kPrompt; logical += 3) {
        if (logical == kFirst) { continue; }
        const bool written = logical > kFirst && logical < kEnd / 64;
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            const int byte = value(plane, logical) ^ (written ? 0xff : 0);
            (written ? stored : kept) =
                (written ? stored : kept) &&
                holds(page_at(plane, mapped[logical]), 0, page_bytes(plane), byte);
        }
    }
    expect(stored, "a page the pass wrote did not reach its place");
    expect(kept, "a pass changed a page it only read");

    // Closed, the pages are free again and the prompt's oldest host pages take them; a reservation
    // that needs them closes the window by itself.
    window.close();
    addresses.raise_pages(prompt, 0, kPages, device.stream);
    std::vector<std::int32_t> held = table(prompt, kPrompt);
    for (const std::int32_t page : table(other, kPrefix + 4)) { held.push_back(page); }
    std::ranges::sort(held);
    held.erase(std::ranges::unique(held).begin(), held.end());
    expect(!window.is_open() &&
               std::ranges::count_if(held, [](std::int32_t page) { return page < kDevice; }) ==
                   kDevice,
           "the prompt window's pages did not return to the pool");
    expect(pass(over_tier, true) != nullptr && window.is_open(),
           "the prompt window did not open again");
    std::optional<ninfer::DeviceKVPageReservation> rest = pool.reserve(pool.available_pages());
    expect(rest.has_value() && !window.is_open(),
           "a reservation did not get the prompt window's pages");
    expect(window.missing_pages(addresses, over_tier) == plan.pages &&
               pass(over_tier, true) == nullptr,
           "the prompt window took pages promised to a reservation");
}

void test_abandoned_stores_return_resources(ninfer::DeviceContext& device) {
    ninfer::LayoutBuilder builder;
    ninfer::DeviceKVPagePoolSpec page_spec{
        .page_group_count = 8,
        .geometry =
            {
                .page_tokens        = static_cast<std::uint32_t>(ninfer::kPagedKVPageSize),
                .device_plane_order = ninfer::PagedKVPlaneOrder::PageMajor,
                .planes = {{.dtype = ninfer::DType::BF16, .leading_extent = 8, .head_extent = 2}},
            },
    };
    const ninfer::DeviceKVPagePoolLayout page_layout =
        ninfer::plan_device_kv_page_pool(builder, page_spec);
    const ninfer::KVExecutionTableLayout table_layout =
        ninfer::plan_kv_execution_tables(builder, {.logical_page_capacity = 4, .table_rows = 2});
    ninfer::DeviceArena arena(builder.finish(256));
    const ninfer::DeviceSpan backing{arena.base(), arena.capacity()};
    ninfer::DeviceKVPagePool physical_pages(backing, page_layout);
    ninfer::KVExecutionTablePool physical_tables(backing, table_layout, physical_pages);
    const ninfer::HostKVPageLayout host_layout =
        ninfer::plan_host_kv_page_layout(physical_pages.geometry());
    const std::array host_layouts{host_layout};
    ninfer::HostKVArena host_arena(host_layout.page_stride * 8, host_layouts);

    {
        store::LogicalKVPageStore pages(physical_pages, physical_pages.capacity_pages() + 8U);
        store::HostKVExtentStore extents(host_arena, 8);
        store::KVAddressSpaceStore addresses(pages, physical_tables, 4, 4);
        const auto retained = addresses.create_active(1, 1, {});
        expect(retained.has_value(), "abandoned-store retained address");
        if (!retained) { return; }
        addresses.ensure_mapped_to_tokens(*retained, 64, device.stream);
        device.synchronize();
        addresses.commit_frontier(*retained, 64);
        addresses.deactivate(*retained);
        const std::array membership{addresses.logical_page(*retained, 0)};
        auto backup = extents.prepare(pages, membership);
        expect(backup.has_value(), "abandoned-store Host extent reservation");
        if (!backup) { return; }
        physical_pages.copy_to_host(extents.device_sources(*backup), extents.writable_view(*backup),
                                    device.transfer_stream);
        CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
        (void)extents.publish(std::move(*backup));

        const auto active = addresses.create_active(4, 0, {});
        expect(active.has_value(), "abandoned-store active address");
        if (!active) { return; }
        addresses.ensure_mapped_to_tokens(*active, 65, device.stream);
        device.synchronize();
        expect(physical_pages.allocated_pages() == 3 && physical_pages.reserved_pages() == 2 &&
                   host_arena.occupied_bytes() == host_layout.page_stride,
               "abandoned stores hold Device pages, a growth reservation and Host KV");
    }
    expect(physical_pages.allocated_pages() == 0 && physical_pages.reserved_pages() == 0 &&
               host_arena.occupied_bytes() == 0,
           "abandoning live stores returns Device pages, reservations and Host KV to the pools");

    store::LogicalKVPageStore pages(physical_pages, physical_pages.capacity_pages() + 8U);
    store::KVAddressSpaceStore addresses(pages, physical_tables, 4, 4);
    const auto reused = addresses.create_active(4, 0, {});
    expect(reused.has_value() && addresses.bound_row(*reused) == 0,
           "a rebuilt store rebinds the execution row an abandoned address held");
    if (reused) {
        addresses.deactivate(*reused);
        expect(addresses.release(*reused), "rebuilt-store address releases");
    }

    const q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 1,
                .conv_channels  = 8,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 4,
                .slot_count     = 2,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 8,
    };
    ninfer::LayoutBuilder state_builder;
    const q36::StateImageDeviceLayout state_layout =
        q36::plan_state_image_device_pool(state_builder, spec);
    q36::HostStatePool host_states(state_layout.host, 2);
    const auto first  = host_states.allocate();
    const auto second = host_states.allocate();
    expect(first && second && !host_states.allocate(), "Host StateImage pool fills");
    host_states.release_all();
    expect(host_states.occupied() == 0 && !host_states.release(*first) && host_states.allocate() &&
               host_states.allocate(),
           "Host StateImage release_all frees every slot and stales outstanding handles");
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(count_err);

    try {
        ninfer::DeviceContext device(0);
        test_state_store(device);
        test_kv_store(device);
        test_abandoned_stores_return_resources(device);
        test_tier_exchange(device);
        test_yielding_prompt(device);
        test_shared_exchange_and_recall_index(device);
        test_prompt_window(device);
        device.synchronize();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
