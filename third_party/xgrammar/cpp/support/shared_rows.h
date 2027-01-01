/*!
 * \file xgrammar/support/shared_rows.h
 * \brief A NInfer addition: see NINFER.md.
 */
#ifndef XGRAMMAR_SUPPORT_SHARED_ROWS_H_
#define XGRAMMAR_SUPPORT_SHARED_ROWS_H_

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "compact_2d_array.h"
#include "logging.h"

namespace xgrammar {

/*!
 * \brief The rows of a Compact2DArray for a parser's history, which only grows and shrinks at its
 * end, and which every fork of the parser copies. All but the last rows lie in blocks of kRows that
 * the copies share, so a copy costs a pointer a block and the rows at the end, whatever the length.
 * \note Inserting or popping rows invalidates the existing Row objects.
 */
template <typename DataType>
class SharedRows {
 public:
  using Rows = Compact2DArray<DataType>;
  using Row = typename Rows::Row;

  int32_t size() const { return static_cast<int32_t>(blocks_.size()) * kRows + tail_.size(); }

  Row operator[](int32_t i) const {
    XGRAMMAR_DCHECK(i >= 0 && i < size()) << "SharedRows index " << i << " is out of bound";
    const int32_t block = i / kRows;
    return block < static_cast<int32_t>(blocks_.size())
               ? (*blocks_[block])[i % kRows]
               : tail_[i - static_cast<int32_t>(blocks_.size()) * kRows];
  }

  Row Back() const { return (*this)[size() - 1]; }

  int32_t PushBack(const std::vector<DataType>& row) {
    return PushBack(row.data(), static_cast<int32_t>(row.size()));
  }

  int32_t PushBack(const Row& row) { return PushBack(row.data, row.data_len); }

  int32_t PushBack(const DataType* data, int32_t data_len) {
    // Appended before a block leaves the tail: `data` may be a row of it.
    tail_.PushBack(data, data_len);
    if (tail_.size() == 2 * kRows) Seal();
    return size() - 1;
  }

  void PushBackInLatestRow(const DataType& element) {
    if (tail_.size() == 0) Reopen();
    tail_.PushBackInLatestRow(element);
  }

  void PopBack(int32_t cnt) {
    if (cnt > tail_.size()) {
      cnt -= tail_.size();
      tail_ = Rows();
      blocks_.resize(blocks_.size() - cnt / kRows);
      cnt %= kRows;
      if (cnt == 0) return;
      Reopen();
    }
    tail_.PopBack(cnt);
  }

 private:
  // The tail holds one to two blocks' rows when it gives one away. A matcher tries token after
  // token from the same place, and its rows then come and go without moving a block.
  static constexpr int32_t kRows = 256;

  void Seal() {
    auto block = std::make_shared<Rows>();
    Rows rest;
    for (int32_t i = 0; i < tail_.size(); ++i) (i < kRows ? *block : rest).PushBack(tail_[i]);
    blocks_.push_back(std::move(block));
    tail_ = std::move(rest);
  }

  // The last block's rows become the (empty) tail's own again; its other holders keep the block.
  void Reopen() {
    XGRAMMAR_DCHECK(!blocks_.empty()) << "SharedRows has no row";
    tail_ = *blocks_.back();
    blocks_.pop_back();
  }

  std::vector<std::shared_ptr<const Rows>> blocks_;
  Rows tail_;
};

}  // namespace xgrammar

#endif  // XGRAMMAR_SUPPORT_SHARED_ROWS_H_
