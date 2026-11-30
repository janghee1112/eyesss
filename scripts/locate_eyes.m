#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#include <float.h>
#include <math.h>

// Coordinates are fractions of the original image, measured from its top left.
static CGPoint eyeCenter(VNFaceLandmarkRegion2D *eye, CGRect box) {
    CGPoint center = {0, 0};
    for (NSUInteger i = 0; i < eye.pointCount; ++i) {
        CGPoint p = eye.normalizedPoints[i];
        center.x += p.x;
        center.y += p.y;
    }
    center.x = box.origin.x + box.size.width * center.x / eye.pointCount;
    center.y = 1.0 - (box.origin.y + box.size.height * center.y / eye.pointCount);
    return center;
}

#ifdef EYE_LIVE
// A separate request handler avoids reusing the landmark detector's cached proposals.
// The rectangle is a search region only; its pose and eye positions are unreliable
// on partially covered faces. Return normalized left/top/width/height.
int faceCandidatesInJPEG(const void *bytes, size_t length, double *boxes, int capacity) {
    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        CGImagePropertyOrientation orientations[] = {
            kCGImagePropertyOrientationUp, kCGImagePropertyOrientationUpMirrored
        };
        // Some partially covered faces produce a proposal only in the flipped
        // view. Only retry an empty result. Never discard a multiple-face result.
        for (int i = 0; i < 2; i++) {
            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc]
                initWithData:data orientation:orientations[i] options:@{}];
            VNDetectFaceRectanglesRequest *request = [VNDetectFaceRectanglesRequest new];
            request.revision = VNDetectFaceRectanglesRequestRevision3;
            NSError *error = nil;
            if (![handler performRequests:@[request] error:&error]) return -1;
            int count = (int)request.results.count;
            if (!count) continue;
            if (count > capacity) return count;
            for (int j = 0; j < count; ++j) {
                CGRect rect = request.results[j].boundingBox;
                double *box = boxes + 4 * j;
                box[0] = i == 0 ? rect.origin.x : 1.0 - rect.origin.x - rect.size.width;
                box[1] = 1.0 - rect.origin.y - rect.size.height;
                box[2] = rect.size.width;
                box[3] = rect.size.height;
            }
            return count;
        }
        return 0;
    }
}

int faceBoxInJPEG(const void *bytes, size_t length, double box[4]) {
    int count = faceCandidatesInJPEG(bytes, length, box, 1);
    return count > 1 ? 2 : count;
}

// Each eye returns center x/y, width, height, and the lower eyelid y.
static void eyeGeometry(VNFaceLandmarkRegion2D *eye, CGRect box, double result[5]) {
    CGPoint center = eyeCenter(eye, box);
    double minX = DBL_MAX, minY = DBL_MAX, maxX = -DBL_MAX, maxY = -DBL_MAX;
    for (NSUInteger i = 0; i < eye.pointCount; ++i) {
        CGPoint p = eye.normalizedPoints[i];
        minX = fmin(minX, p.x);
        maxX = fmax(maxX, p.x);
        minY = fmin(minY, p.y);
        maxY = fmax(maxY, p.y);
    }
    result[0] = center.x;
    result[1] = center.y;
    result[2] = (maxX - minX) * box.size.width;
    result[3] = (maxY - minY) * box.size.height;
    result[4] = 1.0 - box.origin.y - minY * box.size.height;
}

int eyesInFaceJPEG(const void *bytes, size_t length, const double box[4], double result[10]) {
    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        CGRect bounds = CGRectMake(box[0], 1.0 - box[1] - box[3], box[2], box[3]);
        VNFaceObservation *face = [VNFaceObservation observationWithBoundingBox:bounds];
        VNDetectFaceLandmarksRequest *request = [VNDetectFaceLandmarksRequest new];
        request.inputFaceObservations = @[face];
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithData:data options:@{}];
        if (![handler performRequests:@[request] error:nil] || request.results.count != 1) return 0;
        face = request.results.firstObject;
        VNFaceLandmarkRegion2D *a = face.landmarks.leftEye, *b = face.landmarks.rightEye;
        if (!a.pointCount || !b.pointCount) return 0;
        eyeGeometry(a, face.boundingBox, result);
        eyeGeometry(b, face.boundingBox, result + 5);
        return 1;
    }
}

static double aperture(VNFaceLandmarkRegion2D *eye, double widthScale, double heightScale) {
    NSUInteger n = eye.pointCount;
    if (n < 4) return -1;
    const CGPoint *points = eye.normalizedPoints;
    NSUInteger left = 0, right = 0;
    double twiceArea = 0;
    for (NSUInteger i = 0; i < n; ++i) {
        if (points[i].x < points[left].x) left = i;
        if (points[i].x > points[right].x) right = i;
        CGPoint next = points[(i + 1) % n];
        twiceArea += points[i].x * next.y - points[i].y * next.x;
    }
    double width = hypot((points[right].x - points[left].x) * widthScale,
                         (points[right].y - points[left].y) * heightScale);
    return width >= 2 ? fabs(twiceArea) * widthScale * heightScale / (2 * width * width) : -1;
}

int eyeAperturesInJPEG(const void *bytes, size_t length, int width, int height, double result[2]) {
    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithData:data options:@{}];
        VNDetectFaceLandmarksRequest *request = [VNDetectFaceLandmarksRequest new];
        if (![handler performRequests:@[request] error:nil] || request.results.count != 1) return 0;
        VNFaceObservation *face = request.results.firstObject;
        double w = width * face.boundingBox.size.width, h = height * face.boundingBox.size.height;
        result[0] = aperture(face.landmarks.leftEye, w, h);
        result[1] = aperture(face.landmarks.rightEye, w, h);
        return result[0] >= 0 && result[1] >= 0;
    }
}

static double horizontalSpan(VNFaceLandmarkRegion2D *eye) {
    double low = DBL_MAX, high = -DBL_MAX;
    for (NSUInteger i = 0; i < eye.pointCount; ++i) {
        low = fmin(low, eye.normalizedPoints[i].x);
        high = fmax(high, eye.normalizedPoints[i].x);
    }
    return high - low;
}

// Live status: -1 = Vision failure, 0 = no face, 1 = usable,
// 2 = multiple faces, 3 = missing eye region, 4 = poor viewing angle.
int locateEyesInJPEG(const void *bytes, size_t length, double coords[4]) {
    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithData:data options:@{}];
        VNDetectFaceLandmarksRequest *request = [VNDetectFaceLandmarksRequest new];
        NSError *error = nil;
        if (![handler performRequests:@[request] error:&error]) return -1;
        if (!request.results.count) return 0;
        if (request.results.count != 1) return 2;
        VNFaceObservation *face = request.results.firstObject;
        VNFaceLandmarkRegion2D *a = face.landmarks.leftEye;
        VNFaceLandmarkRegion2D *b = face.landmarks.rightEye;
        if (!a.pointCount || !b.pointCount) return 3;
        // Large head turns or a severely foreshortened eye are unreliable.
        double aw = horizontalSpan(a), bw = horizontalSpan(b);
        if (fabs(face.yaw.doubleValue) > 0.70 ||
            fmin(aw, bw) <= 0.45 * fmax(aw, bw)) return 4;
        CGPoint p = eyeCenter(a, face.boundingBox);
        CGPoint q = eyeCenter(b, face.boundingBox);
        coords[0] = p.x; coords[1] = p.y; coords[2] = q.x; coords[3] = q.y;
        return 1;
    }
}
#else
int main(void) {
    char *line = NULL;
    size_t size = 0;
    while (getline(&line, &size, stdin) != -1) {
        @autoreleasepool {
            line[strcspn(line, "\r\n")] = 0;
            NSURL *file = [NSURL fileURLWithPath:[NSString stringWithUTF8String:line]];
            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:file options:@{}];
            VNDetectFaceLandmarksRequest *request = [VNDetectFaceLandmarksRequest new];
            NSError *error = nil;
            if (![handler performRequests:@[request] error:&error]) {
                fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
                free(line);
                return 1;
            }
            printf("%lu", (unsigned long)request.results.count);
            if (request.results.count == 1) {
                VNFaceObservation *face = request.results.firstObject;
                VNFaceLandmarkRegion2D *a = face.landmarks.leftEye;
                VNFaceLandmarkRegion2D *b = face.landmarks.rightEye;
                if (a.pointCount > 0 && b.pointCount > 0) {
                    CGPoint p = eyeCenter(a, face.boundingBox);
                    CGPoint q = eyeCenter(b, face.boundingBox);
                    printf(" %.8f %.8f %.8f %.8f", p.x, p.y, q.x, q.y);
                }
            }
            putchar('\n');
            fflush(stdout);
        }
    }
    free(line);
    return 0;
}
#endif
