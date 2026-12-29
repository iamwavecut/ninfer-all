"""Adapt pinned CUI renderer sources in the build tree. Never edit the checkout."""
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
code = source.read_text()
backend = source.stem.removeprefix("cui_render_")


def replace(old, new):
    global code
    if code.count(old) != 1:
        raise RuntimeError(f"Unrecognized CUI source at {old!r}")
    code = code.replace(old, new)


if backend == "metal":
    replace("if (!readback) return !rgba;", """if (!readback) {
            [cmd waitUntilCompleted];
            return !rgba && drawn && cmd.status == MTLCommandBufferStatusCompleted;
        }""")
    status = """if (cui__mtl_render(r, dd, NULL)) return 1;
    return cui__mtl_win(r).last.status == MTLCommandBufferStatusError ? -1 : 0;"""
else:
    replace("struct cui_gpu_renderer {", "struct cui_gpu_renderer {\n    bool submitted;")
    if backend == "vulkan":
        # Load the optional loader only after there is a real window. One build
        # can present on either desktop, including XWayland.
        start = code.index("#ifdef CUI_WAYLAND")
        end = code.index("#include <math.h>", start)
        code = code[:start] + '#include <volk.h>\n' + code[end:]
        start = code.index("#ifdef CUI_WAYLAND")
        end = code.index("    VkApplicationInfo", start)
        code = code[:start] + """    if (volkInitialize() != VK_SUCCESS) return false;
    const char *exts[2] = {VK_KHR_SURFACE_EXTENSION_NAME,
        r->xwin->wl_surface ? VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME : VK_KHR_XLIB_SURFACE_EXTENSION_NAME};
""" + code[end:]
        replace("return vkCreateInstance(&info, NULL, &r->instance) == VK_SUCCESS;",
                """if (vkCreateInstance(&info, NULL, &r->instance) != VK_SUCCESS) return false;
    volkLoadInstance(r->instance);
    return true;""")
        replace("#ifdef CUI_WAYLAND\n    VkWayland", "if (r->xwin->wl_surface) {\n    VkWayland")
        replace("#else\n    VkXlib", "}\n    VkXlib")
        replace("return vkCreateXlibSurfaceKHR(r->instance, &info, NULL, &r->surface);\n#endif",
                "return vkCreateXlibSurfaceKHR(r->instance, &info, NULL, &r->surface);")
        replace("int score = want ?", """if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        int score = want ?""")
        replace("else r->stale = true;\n    }\n    if (!acquired)", """else if (res == VK_ERROR_DEVICE_LOST) { r->lost = true; return false; }
        else r->stale = true;
    }
    if (!acquired)""")
        replace("if (vkQueuePresentKHR(r->queue, &pi) != VK_SUCCESS) r->stale = true;",
                """VkResult result = vkQueuePresentKHR(r->queue, &pi);
    r->submitted = result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
    if (result == VK_ERROR_DEVICE_LOST) r->lost = true;
    if (result != VK_SUCCESS) r->stale = true;""")
        method = "vk"
    else:
        replace("if (fits) D3D12CreateDevice", "if (fits && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) D3D12CreateDevice")
        replace("if (shown == DXGI_ERROR_DEVICE_REMOVED", "r->submitted = shown == S_OK;\n    if (shown == DXGI_ERROR_DEVICE_REMOVED")
        method = "d3d12"
    status = f"""r->submitted = false;
    bool ok = cui__{method}_render(r, dd, NULL);
    return r->lost ? -1 : ok && r->submitted;"""

replace("void cui_gpu_render(cui_gpu_renderer *r, const cui_draw_data *dd) {",
        """int desktop_present(cui_gpu_renderer *r, const cui_draw_data *dd) {
    """ + status + """
}
void cui_gpu_render(cui_gpu_renderer *r, const cui_draw_data *dd) {""")
output.write_text(code)
