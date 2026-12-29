#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>

bool cocoa_pixels(void* handle, const void* bgra, int width, int height) {
    @autoreleasepool {
        NSView* view = [(__bridge NSWindow*)handle contentView];
        if (!view) return false;
        if (!view.layer || [view.layer isKindOfClass:[CAMetalLayer class]]) {
            view.layer      = [CALayer layer];
            view.wantsLayer = YES;
        }
        CFDataRef data           = CFDataCreate(NULL, bgra, (CFIndex)width * height * 4);
        CGDataProviderRef source = CGDataProviderCreateWithCFData(data);
        CGColorSpaceRef rgb      = CGColorSpaceCreateDeviceRGB();
        CGImageRef image = CGImageCreate(width, height, 8, 32, width * 4, rgb,
                                         kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst,
                                         source, NULL, false, kCGRenderingIntentDefault);
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        view.layer.contents = (__bridge id)image;
        [CATransaction commit];
        CGImageRelease(image);
        CGColorSpaceRelease(rgb);
        CGDataProviderRelease(source);
        CFRelease(data);
        return image != NULL;
    }
}

unsigned cocoa_accent(void) {
    @autoreleasepool {
        NSColor* color =
            [NSColor.controlAccentColor colorUsingColorSpace:NSColorSpace.sRGBColorSpace];
        return ((unsigned)(color.redComponent * 255) << 16) |
               ((unsigned)(color.greenComponent * 255) << 8) |
               (unsigned)(color.blueComponent * 255);
    }
}

bool cocoa_motion(void) {
    return !NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
}
