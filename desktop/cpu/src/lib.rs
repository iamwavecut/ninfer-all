use cpui_render::{Color, Font, FontKind, FontSet, FontSpec, FontStack, Rect, Renderer};
use std::ffi::{CStr, c_char};
use unicode_segmentation::UnicodeSegmentation;

/// # Safety
/// The caller supplies a UTF-8 C string and space for at least one offset
/// per byte plus the final insertion point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn desktop_text_stops(
    text: *const c_char,
    words: bool,
    offsets: *mut usize,
) -> usize {
    let bytes = unsafe { CStr::from_ptr(text) }.to_bytes();
    let out = unsafe { std::slice::from_raw_parts_mut(offsets, bytes.len() + 1) };
    let Ok(value) = std::str::from_utf8(bytes) else {
        return 0;
    };
    let mut count = 0;
    let mut record = |(offset, _)| {
        out[count] = offset;
        count += 1;
    };
    if words {
        value.split_word_bound_indices().for_each(&mut record);
    } else {
        value.grapheme_indices(true).for_each(&mut record);
    }
    out[count] = bytes.len();
    count + 1
}

/// # Safety
/// The renderer and the UTF-8 string must stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cpu_advance(
    renderer: &Renderer,
    text: *const c_char,
    size: f32,
    bold: bool,
) -> f32 {
    let value = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    let font = Font::ui(size);
    renderer
        .font_system()
        .measure(if bold { font.bold() } else { font }, &value)
}

const CHINESE: &[u8] = include_bytes!("../../fonts/UI-SC.ttf");
const JAPANESE: &[u8] = include_bytes!("../../fonts/UI-JP.ttf");
const ICONS: &[u8] = include_bytes!(concat!(env!("CUI_FONTS"), "/Lucide-CUI.ttf"));
const INTER: &[u8] = include_bytes!(concat!(env!("DESKTOP_FONTS"), "/Inter-Regular.ttf"));
const STRONG: &[u8] = include_bytes!(concat!(env!("DESKTOP_FONTS"), "/Inter-SemiBold.ttf"));

#[unsafe(no_mangle)]
pub extern "C" fn desktop_font(role: u8, size: &mut usize) -> *const u8 {
    let bytes = match role {
        1 => STRONG,
        2 => ICONS,
        3 => CHINESE,
        4 => JAPANESE,
        _ => INTER,
    };
    *size = bytes.len();
    bytes.as_ptr()
}

#[repr(C)]
pub struct Item {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: u32,
    text: *const c_char,
    size: f32,
    bold: bool,
    icon: bool,
    align_end: bool,
    top: f32,
    bottom: f32,
    blur: f32,
    offset: f32,
    opacity: f32,
}

#[unsafe(no_mangle)]
pub extern "C" fn cpu_create(width: f32, height: f32, scale: f32, japanese: bool) -> *mut Renderer {
    let mut fonts = FontSet::default();
    // A shared code point can have different simplified Chinese and Japanese forms.
    // Keep the other face accessible for the language picker.
    let pair = if japanese {
        fonts.cjk_language = Some("ja".into());
        [JAPANESE, CHINESE]
    } else {
        [CHINESE, JAPANESE]
    };
    fonts.ui = [INTER, STRONG, pair[0], pair[1]]
        .into_iter()
        .map(FontSpec::Bytes)
        .collect();
    fonts.add(FontStack::proportional(vec![FontSpec::Bytes(ICONS)]));
    match Renderer::offscreen_with(width, height, scale, Color::hex(0xffffff), &fonts) {
        Ok(renderer) => Box::into_raw(Box::new(renderer)),
        Err(e) => {
            eprintln!("CPUI: {e}");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// The host owns the renderer and all UTF-8 strings through this synchronous draw.
/// The returned buffer lasts until the next draw or drop.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cpu_draw(
    renderer: &mut Renderer,
    items: *const Item,
    count: usize,
    width: &mut u32,
    height: &mut u32,
) -> *const u32 {
    let list = unsafe { std::slice::from_raw_parts(items, count) };
    renderer.draw(|frame| {
        for item in list {
            let rect = Rect::new(item.x, item.y, item.w, item.h);
            let ink = Color::hex(item.color);
            let clip = Rect::new(0.0, item.top, 65536.0, (item.bottom - item.top).max(0.));
            if item.blur > 0.0 {
                frame.within(clip, |f| {
                    f.shadow(
                        rect,
                        item.radius,
                        item.blur,
                        item.offset,
                        ink.alpha(item.opacity),
                        None,
                    )
                });
            } else if item.text.is_null() {
                frame.rect_clipped(rect, item.radius, ink, clip);
            } else {
                let text = unsafe { std::ffi::CStr::from_ptr(item.text) }.to_string_lossy();
                let font = if item.icon {
                    Font::new(FontKind::Custom(0), item.size)
                } else {
                    Font::ui(item.size)
                };
                let top = item.top.max(item.y);
                let height = (item.bottom.min(item.y + item.h) - top).max(0.0);
                let baseline = item.y + frame.metrics(font).ascent;
                let face = if item.bold { font.bold() } else { font };
                let x = if item.align_end {
                    item.x + (item.w - frame.measure(face, &text)).max(0.0)
                } else {
                    item.x
                };
                frame.text(
                    face,
                    (x, baseline),
                    &text,
                    ink,
                    Rect::new(item.x, top, item.w, height),
                );
            }
        }
    });
    let pixels = renderer.snapshot().expect("offscreen renderer");
    *width = pixels.width;
    *height = pixels.height;
    pixels.pixels.as_ptr()
}

/// # Safety
/// The pointer must be a live renderer returned by cpu_create. Call once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cpu_drop(ptr: *mut Renderer) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr) });
    }
}
mod archive;
mod files;
mod launcher;
