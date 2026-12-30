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

bool cocoa_contrast(void) {
    return NSWorkspace.sharedWorkspace.accessibilityDisplayShouldIncreaseContrast;
}

bool cocoa_motion(void) {
    return !NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
}

void cocoa_numbers(char* name, char* decimal, char* separator, int* first, int* next) {
    @autoreleasepool {
        NSLocale* locale             = NSLocale.currentLocale;
        NSNumberFormatter* formatter = [[NSNumberFormatter alloc] init];
        formatter.locale             = locale;
        formatter.numberStyle        = NSNumberFormatterDecimalStyle;
        [locale.localeIdentifier getCString:name maxLength:128 encoding:NSUTF8StringEncoding];
        [formatter.decimalSeparator getCString:decimal maxLength:128 encoding:NSUTF8StringEncoding];
        [formatter.groupingSeparator getCString:separator
                                      maxLength:128
                                       encoding:NSUTF8StringEncoding];
        if (formatter.usesGroupingSeparator) {
            *first = (int)formatter.groupingSize;
            *next  = (int)formatter.secondaryGroupingSize;
        }
    }
}

void cocoa_readings(char* before, char* after, char* time) {
    @autoreleasepool {
        NSNumberFormatter* percent = [[NSNumberFormatter alloc] init];
        percent.locale             = NSLocale.currentLocale;
        percent.numberStyle        = NSNumberFormatterPercentStyle;
        [percent.positivePrefix getCString:before maxLength:128 encoding:NSUTF8StringEncoding];
        [percent.positiveSuffix getCString:after maxLength:128 encoding:NSUTF8StringEncoding];
        NSDateFormatter* clock = [[NSDateFormatter alloc] init];
        clock.locale           = NSLocale.currentLocale;
        clock.timeZone         = [NSTimeZone timeZoneForSecondsFromGMT:0];
        clock.timeStyle        = NSDateFormatterMediumStyle;
        NSDate* sample         = [NSDate dateWithTimeIntervalSince1970:9 * 3600 + 34 * 60 + 56];
        [[clock stringFromDate:sample] getCString:time maxLength:128 encoding:NSUTF8StringEncoding];
    }
}

void cocoa_timestamp(double seconds, char* text) {
    @autoreleasepool {
        NSDateFormatter* formatter = [[NSDateFormatter alloc] init];
        formatter.locale           = NSLocale.currentLocale;
        formatter.dateStyle        = NSDateFormatterShortStyle;
        formatter.timeStyle        = NSDateFormatterShortStyle;
        NSDate* date               = [NSDate dateWithTimeIntervalSince1970:seconds];
        [[formatter stringFromDate:date] getCString:text
                                          maxLength:256
                                           encoding:NSUTF8StringEncoding];
    }
}

void cocoa_date(int year, int month, int day, char* text) {
    @autoreleasepool {
        NSCalendar* calendar =
            [[NSCalendar alloc] initWithCalendarIdentifier:NSCalendarIdentifierGregorian];
        calendar.timeZone          = [NSTimeZone timeZoneForSecondsFromGMT:0];
        NSDate* date               = [calendar dateWithEra:1
                                                      year:year
                                                     month:month
                                                       day:day
                                                      hour:0
                                                    minute:0
                                                    second:0
                                                nanosecond:0];
        NSDateFormatter* formatter = [[NSDateFormatter alloc] init];
        formatter.locale           = NSLocale.currentLocale;
        formatter.timeZone         = calendar.timeZone;
        formatter.dateStyle        = NSDateFormatterShortStyle;
        [[formatter stringFromDate:date] getCString:text
                                          maxLength:128
                                           encoding:NSUTF8StringEncoding];
    }
}
