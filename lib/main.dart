import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show DeviceOrientation;
import 'package:google_mlkit_commons/google_mlkit_commons.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(MaterialApp(
    debugShowCheckedModeBanner: false,
    home: PushUpCounterPage(cameras: cameras),
  ));
}

class PushUpCounterPage extends StatefulWidget {
  final List<CameraDescription> cameras;
  const PushUpCounterPage({super.key, required this.cameras});

  @override
  State<PushUpCounterPage> createState() => _PushUpCounterPageState();
}

class _PushUpCounterPageState extends State<PushUpCounterPage> {
  CameraController? _controller;
  late final PoseDetector _poseDetector;

  bool _isProcessing = false;
  Pose? _latestPose;

  // Ukuran frame mentah dari CameraImage (sebelum rotasi)
  Size? _rawImageSize;
  // Rotasi yang dikirim ke ML Kit (dipakai juga untuk overlay)
  InputImageRotation? _lastRotation;

  int _frames = 0;
  int _count = 0;

  // State machine
  bool _isDown = false;
  DateTime? _lastDownAt;
  DateTime? _lastRepAt;

  // Tuning
  static const double downAngleThresh = 70;
  static const double upAngleThresh = 160;
  static const int minDownHoldMs = 200;
  static const int minRepIntervalMs = 600;

  // Mirror preview & overlay saat kamera depan
  static const bool mirrorPreviewForFront = true;

  // Device orientation map
  final Map<DeviceOrientation, int> _orientations = const {
    DeviceOrientation.portraitUp: 0,
    DeviceOrientation.landscapeLeft: 90,
    DeviceOrientation.portraitDown: 180,
    DeviceOrientation.landscapeRight: 270,
  };

  // debug
  String _dbgFmt = '';
  int _dbgPlanes = 0;

  @override
  void initState() {
    super.initState();
    _poseDetector = PoseDetector(
      options:  PoseDetectorOptions(
        mode: PoseDetectionMode.stream,
        model: PoseDetectionModel.base,
      ),
    );
    _initCamera();
  }

  Future<void> _initCamera() async {
    // Pakai kamera depan
    final front = widget.cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.front,
      orElse: () => widget.cameras.first,
    );

    _controller = CameraController(
      front,
      ResolutionPreset.medium,
      enableAudio: false,
      // Banyak device tetap YUV_420_888; kita handle & konversi
      imageFormatGroup: Platform.isAndroid
          ? ImageFormatGroup.yuv420
          : ImageFormatGroup.bgra8888,
    );

    await _controller!.initialize();
    await _controller!.startImageStream(_onCameraImage);
    if (mounted) setState(() {});
  }

  Future<void> _onCameraImage(CameraImage image) async {
    if (_isProcessing) return;
    _isProcessing = true;

    try {
      _frames++;
      if (_frames % 2 == 1) {
        _isProcessing = false;
        return;
      }

      final input = _inputImageFromCameraImage(image);
      if (input == null) {
        _latestPose = null;
        if (mounted) setState(() {});
        return;
      }

      final poses = await _poseDetector.processImage(input);
      if (poses.isNotEmpty) {
        _latestPose = poses.first;
        _rawImageSize = Size(image.width.toDouble(), image.height.toDouble());
        _updateCounterFromPose(_latestPose!);
      } else {
        _latestPose = null;
      }
      if (mounted) setState(() {});
    } catch (e) {
      if (kDebugMode) print('process error: $e');
    } finally {
      _isProcessing = false;
    }
  }

  InputImage? _inputImageFromCameraImage(CameraImage image) {
    final controller = _controller;
    if (controller == null) return null;

    // ROTATION yang dipakai ML Kit (dan overlay)
    final camera = controller.description;
    final sensorOrientation = camera.sensorOrientation;
    InputImageRotation? rotation;
    if (Platform.isIOS) {
      rotation = InputImageRotationValue.fromRawValue(sensorOrientation);
    } else {
      final devOri = controller.value.deviceOrientation ?? DeviceOrientation.portraitUp;
      final rotComp = _orientations[devOri]!;
      final adjusted = camera.lensDirection == CameraLensDirection.front
          ? (sensorOrientation + rotComp) % 360
          : (sensorOrientation - rotComp + 360) % 360;
      rotation = InputImageRotationValue.fromRawValue(adjusted);
    }
    if (rotation == null) return null;
    _lastRotation = rotation;

    // FORMAT
    final fmt = InputImageFormatValue.fromRawValue(image.format.raw);
    _dbgFmt = fmt?.name ?? 'raw(${image.format.raw})';
    _dbgPlanes = image.planes.length;

    // iOS: BGRA8888 single plane
    if (Platform.isIOS) {
      if (fmt != InputImageFormat.bgra8888 || image.planes.length != 1) return null;
      final p = image.planes.first;
      return InputImage.fromBytes(
        bytes: p.bytes,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: InputImageFormat.bgra8888,
          bytesPerRow: p.bytesPerRow,
        ),
      );
    }

    // ANDROID: NV21 langsung, jika tidak → konversi dari YUV_420_888
    if (fmt == InputImageFormat.nv21 && image.planes.length == 1) {
      final p = image.planes.first;
      return InputImage.fromBytes(
        bytes: p.bytes,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: InputImageFormat.nv21,
          bytesPerRow: p.bytesPerRow,
        ),
      );
    } else {
      final nv21 = _yuv420ToNv21(image);
      return InputImage.fromBytes(
        bytes: nv21,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: InputImageFormat.nv21,
          bytesPerRow: image.planes.first.bytesPerRow,
        ),
      );
    }
  }

  /// Convert YUV_420_888 (3-plane) → NV21 (VU interleaved).
  Uint8List _yuv420ToNv21(CameraImage image) {
    final width = image.width;
    final height = image.height;

    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];

    final yRowStride = yPlane.bytesPerRow;
    final uRowStride = uPlane.bytesPerRow;
    final vRowStride = vPlane.bytesPerRow;
    final uPixelStride = uPlane.bytesPerPixel ?? 1;
    final vPixelStride = vPlane.bytesPerPixel ?? 1;

    final ySize = width * height;
    final out = Uint8List(ySize + (width * height) ~/ 2);

    // copy Y per baris (hormati rowStride)
    final yBytes = yPlane.bytes;
    int outIndex = 0;
    for (int row = 0; row < height; row++) {
      final start = row * yRowStride;
      out.setRange(outIndex, outIndex + width, yBytes, start);
      outIndex += width;
    }

    // interleave VU (NV21)
    final uBytes = uPlane.bytes;
    final vBytes = vPlane.bytes;
    final uvWidth = width ~/ 2;
    final uvHeight = height ~/ 2;

    int uvOut = ySize;
    for (int row = 0; row < uvHeight; row++) {
      final uRowStart = row * uRowStride;
      final vRowStart = row * vRowStride;
      for (int col = 0; col < uvWidth; col++) {
        final uIndex = uRowStart + col * uPixelStride;
        final vIndex = vRowStart + col * vPixelStride;
        out[uvOut++] = vBytes[vIndex]; // V
        out[uvOut++] = uBytes[uIndex]; // U
      }
    }
    return out;
  }

  // ===== push-up counter logic =====
  void _updateCounterFromPose(Pose pose) {
    final left = _elbowAngle(
      pose.landmarks[PoseLandmarkType.leftShoulder],
      pose.landmarks[PoseLandmarkType.leftElbow],
      pose.landmarks[PoseLandmarkType.leftWrist],
    );
    final right = _elbowAngle(
      pose.landmarks[PoseLandmarkType.rightShoulder],
      pose.landmarks[PoseLandmarkType.rightElbow],
      pose.landmarks[PoseLandmarkType.rightWrist],
    );
    final angle = _pickAngle(left, right);
    if (angle == null) return;

    final now = DateTime.now();

    final ls = pose.landmarks[PoseLandmarkType.leftShoulder];
    final rs = pose.landmarks[PoseLandmarkType.rightShoulder];
    final lh = pose.landmarks[PoseLandmarkType.leftHip];
    final rh = pose.landmarks[PoseLandmarkType.rightHip];
    if (ls != null && rs != null && lh != null && rh != null) {
      final shouldersY = (ls.y + rs.y) / 2.0;
      final hipsY = (lh.y + rh.y) / 2.0;
      if ((hipsY - shouldersY).abs() > 200) return;
    }

    if (angle < downAngleThresh) {
      if (!_isDown) {
        _isDown = true;
        _lastDownAt = now;
      }
      return;
    }

    if (angle > upAngleThresh) {
      if (_isDown) {
        final heldLongEnough = _lastDownAt != null &&
            now.difference(_lastDownAt!).inMilliseconds >= minDownHoldMs;
        final intervalOk = _lastRepAt == null ||
            now.difference(_lastRepAt!).inMilliseconds >= minRepIntervalMs;

        if (heldLongEnough && intervalOk) {
          _count += 1;
          _lastRepAt = now;
        }
      }
      _isDown = false;
    }
  }

  double? _elbowAngle(PoseLandmark? shoulder, PoseLandmark? elbow, PoseLandmark? wrist) {
    if (shoulder == null || elbow == null || wrist == null) return null;
    return _angle(
      OffsetD(shoulder.x, shoulder.y),
      OffsetD(elbow.x, elbow.y),
      OffsetD(wrist.x, wrist.y),
    );
  }

  double? _pickAngle(double? a, double? b) {
    if (a == null && b == null) return null;
    if (a != null && b != null) return (a - 120).abs() < (b - 120).abs() ? a : b;
    return a ?? b;
  }

  double _angle(OffsetD a, OffsetD b, OffsetD c) {
    final abx = a.dx - b.dx;
    final aby = a.dy - b.dy;
    final cbx = c.dx - b.dx;
    final cby = c.dy - b.dy;
    final dot = abx * cbx + aby * cby;
    final abLen = math.sqrt(abx * abx + aby * aby);
    final cbLen = math.sqrt(cbx * cbx + cby * cby);
    final cosAngle = (dot / (abLen * cbLen)).clamp(-1.0, 1.0);
    return math.acos(cosAngle) * 180 / math.pi;
  }

  @override
  void dispose() {
    _controller?.dispose();
    _poseDetector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(child: _cameraWithOverlay()),
    );
  }

  Widget _cameraWithOverlay() {
    if (!(_controller?.value.isInitialized ?? false)) {
      return const Center(child: CircularProgressIndicator());
    }

    final size = MediaQuery.of(context).size;
    final previewSize = _controller!.value.previewSize!;
    // previewSize biasanya landscape → pakai h/w untuk aspect portrait
    final previewAspect = previewSize.height / previewSize.width;

    final previewWidth = size.width;
    final previewHeight = previewWidth / previewAspect;

    final isFront = _controller!.description.lensDirection == CameraLensDirection.front;

    return Center(
      child: SizedBox(
        width: previewWidth,
        height: previewHeight,
        child: Stack(
          fit: StackFit.expand,
          children: [
            if (isFront && mirrorPreviewForFront)
              Transform(
                alignment: Alignment.center,
                transform: Matrix4.identity()..scale(-1.0, 1.0, 1.0),
                child: CameraPreview(_controller!),
              )
            else
              CameraPreview(_controller!),

         

            Positioned(top: 16, left: 16, child: _CounterBadge(count: _count)),
            Positioned(
              bottom: 12,
              left: 12,
              child: Text(
                'Test Mode\n${_latestPose == null ? 'No pose' : 'Pose ok'} • raufendro-dev pushup_counter',
                style: const TextStyle(color: Colors.white70, fontSize: 12),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _CounterBadge extends StatelessWidget {
  final int count;
  const _CounterBadge({required this.count});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.45),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Text(
        '$count',
        style: const TextStyle(
          color: Colors.white,
          fontSize: 42,
          fontWeight: FontWeight.w800,
        ),
      ),
    );
  }
}

class PosePainter extends CustomPainter {
  final Pose? pose;                 // boleh null
  final Size? rawImageSize;         // ukuran dari CameraImage (belum di-rotate)
  final InputImageRotation? rotation;
  final bool mirror;

  PosePainter({
    required this.pose,
    required this.rawImageSize,
    required this.rotation,
    required this.mirror,
  });

  static const _bones = <List<PoseLandmarkType>>[
    // Torso
    [PoseLandmarkType.leftShoulder, PoseLandmarkType.rightShoulder],
    [PoseLandmarkType.leftHip, PoseLandmarkType.rightHip],
    [PoseLandmarkType.leftShoulder, PoseLandmarkType.leftHip],
    [PoseLandmarkType.rightShoulder, PoseLandmarkType.rightHip],
    // Lengan
    [PoseLandmarkType.leftShoulder, PoseLandmarkType.leftElbow],
    [PoseLandmarkType.leftElbow, PoseLandmarkType.leftWrist],
    [PoseLandmarkType.rightShoulder, PoseLandmarkType.rightElbow],
    [PoseLandmarkType.rightElbow, PoseLandmarkType.rightWrist],
    // Kaki
    [PoseLandmarkType.leftHip, PoseLandmarkType.leftKnee],
    [PoseLandmarkType.leftKnee, PoseLandmarkType.leftAnkle],
    [PoseLandmarkType.rightHip, PoseLandmarkType.rightKnee],
    [PoseLandmarkType.rightKnee, PoseLandmarkType.rightAnkle],
    // Kepala
    [PoseLandmarkType.leftEye, PoseLandmarkType.rightEye],
    [PoseLandmarkType.leftEar, PoseLandmarkType.leftEye],
    [PoseLandmarkType.rightEar, PoseLandmarkType.rightEye],
    [PoseLandmarkType.nose, PoseLandmarkType.leftEye],
    [PoseLandmarkType.nose, PoseLandmarkType.rightEye],
  ];

  @override
  void paint(Canvas canvas, Size size) {
    if (pose == null || rawImageSize == null || rotation == null) return;

    final img = rawImageSize!;
    final rot = rotation!;

    // Ukuran efektif setelah rotasi (untuk scaling)
    final bool rot90 = rot == InputImageRotation.rotation90deg;
    final bool rot270 = rot == InputImageRotation.rotation270deg;
    final Size eff = (rot90 || rot270) ? Size(img.height, img.width) : img;

    if (mirror) {
      canvas.save();
      canvas.translate(size.width, 0);
      canvas.scale(-1, 1);
    }

    final sx = size.width / eff.width;
    final sy = size.height / eff.height;

    // Peta titik (x,y) mentah → ruang setelah rotasi (sesuai preview portrait)
    Offset _mapPoint(double x, double y) {
      double rx = x, ry = y;
      switch (rot) {
        case InputImageRotation.rotation0deg:
          break;
        case InputImageRotation.rotation90deg:  // 90° CW
          rx = img.height - y;
          ry = x;
          break;
        case InputImageRotation.rotation180deg:
          rx = img.width - x;
          ry = img.height - y;
          break;
        case InputImageRotation.rotation270deg: // 270° CW
          rx = y;
          ry = img.width - x;
          break;
      }
      return Offset(rx * sx, ry * sy);
    }

    final dotPaint = Paint()
      ..color = Colors.lightGreenAccent
      ..style = PaintingStyle.fill;

    final bonePaint = Paint()
      ..color = Colors.greenAccent
      ..strokeWidth = 3;

    Offset? p(PoseLandmarkType t) {
      final lm = pose!.landmarks[t];
      if (lm == null) return null;
      return _mapPoint(lm.x, lm.y);
    }

    // bones
    for (final pair in _bones) {
      final a = p(pair[0]);
      final b = p(pair[1]);
      if (a != null && b != null) canvas.drawLine(a, b, bonePaint);
    }

    // keypoints
    for (final e in pose!.landmarks.entries) {
      final pt = p(e.key);
      if (pt != null) canvas.drawCircle(pt, 4, dotPaint);
    }

    if (mirror) canvas.restore();
  }

  @override
  bool shouldRepaint(covariant PosePainter old) =>
      old.pose != pose ||
      old.rawImageSize != rawImageSize ||
      old.rotation != rotation ||
      old.mirror != mirror;
}

class OffsetD {
  final double dx, dy;
  const OffsetD(this.dx, this.dy);
}
