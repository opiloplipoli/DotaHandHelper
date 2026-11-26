using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace DotaHandHelper
{
    // ---------- 1. МОДЕЛИ И ИНТЕРФЕЙСЫ ----------
    // Координаты точек - в ПИКСЕЛЯХ кадра (так расстояния не искажаются из-за пропорций кадра).
    public class Landmark
    {
        public float X { get; set; }
        public float Y { get; set; }
        public float Z { get; set; }
    }

    public enum HandGesture { None, Fist, OpenPalm }

    public interface ICameraCapture { bool ReadFrame(Mat frame); }
    public interface IHandDetector { List<Landmark> DetectHands(Mat frame); }
    public interface IGestureClassifier { HandGesture Classify(List<Landmark> landmarks); }
    public interface IInputSimulator { void SendKey(HandGesture gesture); }

    // ---------- 2. ДЕТЕКТОР: MediaPipe Hand Landmark (ONNX) ----------
    // Модель принимает кадр 224x224 с рукой и возвращает 21 точку скелета.
    // Ищем руку в рамке справа; после первого успеха рамка следует за рукой (трекинг).
    public class OnnxHandLandmarkDetector : IHandDetector, IDisposable
    {
        private const int InputSize = 224;
        private const float MinConfidence = 0.6f;

        private readonly InferenceSession _session;
        private readonly string _inputName;
        private readonly bool _nchw;
        private List<Landmark>? _prev;

        private static readonly (int, int)[] Connections =
        {
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        };

        public OnnxHandLandmarkDetector(string modelPath)
        {
            if (!File.Exists(modelPath))
                throw new FileNotFoundException(
                    "Не найдена модель руки. Скачайте hand_landmark.onnx и положите рядом с exe (см. README).", modelPath);

            _session = new InferenceSession(modelPath);

            var input = _session.InputMetadata.First();
            _inputName = input.Key;
            var dims = input.Value.Dimensions;
            _nchw = dims.Length == 4 && dims[1] == 3;

            Console.WriteLine($"Вход модели: {_inputName} [{string.Join(",", dims)}] ({(_nchw ? "NCHW" : "NHWC")})");
            foreach (var o in _session.OutputMetadata)
                Console.WriteLine($"Выход модели: {o.Key} [{string.Join(",", o.Value.Dimensions)}]");
        }

        public List<Landmark> DetectHands(Mat frame)
        {
            Rect crop = _prev != null ? CropFromLandmarks(_prev, frame.Size()) : DefaultCrop(frame.Size());
            Cv2.Rectangle(frame, crop, _prev != null ? new Scalar(0, 255, 0) : new Scalar(255, 200, 0), 2);

            using var cropMat = new Mat(frame, crop);
            using var resized = new Mat();
            using var rgb = new Mat();
            using var f32 = new Mat();

            Cv2.Resize(cropMat, resized, new Size(InputSize, InputSize));
            Cv2.CvtColor(resized, rgb, ColorConversionCodes.BGR2RGB);
            rgb.ConvertTo(f32, MatType.CV_32FC3, 1.0 / 255.0);
            f32.GetArray(out Vec3f[] pixels);

            var tensor = _nchw
                ? new DenseTensor<float>(new[] { 1, 3, InputSize, InputSize })
                : new DenseTensor<float>(new[] { 1, InputSize, InputSize, 3 });

            for (int i = 0; i < pixels.Length; i++)
            {
                int y = i / InputSize, x = i % InputSize;
                if (_nchw)
                {
                    tensor[0, 0, y, x] = pixels[i].Item0;
                    tensor[0, 1, y, x] = pixels[i].Item1;
                    tensor[0, 2, y, x] = pixels[i].Item2;
                }
                else
                {
                    tensor[0, y, x, 0] = pixels[i].Item0;
                    tensor[0, y, x, 1] = pixels[i].Item1;
                    tensor[0, y, x, 2] = pixels[i].Item2;
                }
            }

            using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, tensor) });

            // Выходы определяем по размеру: 63 числа = 21 точка x (x,y,z), 1 число = уверенность.
            // Точки в пикселях (0..224) отличаем от "мировых" (метры) по величине значений.
            float[]? coords = null;
            float? confidence = null;
            foreach (var r in results)
            {
                var data = r.AsEnumerable<float>().ToArray();
                if (data.Length == 63)
                {
                    if (coords == null || data.Max(Math.Abs) > coords.Max(Math.Abs)) coords = data;
                }
                else if (data.Length == 1 && confidence == null)
                {
                    confidence = data[0]; // первый скалярный выход = наличие руки
                }
            }

            if (coords == null || (confidence ?? 1f) < MinConfidence)
            {
                _prev = null; // рука потеряна - возвращаемся к поиску в рамке
                return new List<Landmark>();
            }

            float scale = coords.Max(Math.Abs) <= 2.0f ? InputSize : 1f; // вдруг координаты нормализованы
            var landmarks = new List<Landmark>(21);
            for (int i = 0; i < 21; i++)
            {
                landmarks.Add(new Landmark
                {
                    X = crop.X + coords[i * 3] * scale / InputSize * crop.Width,
                    Y = crop.Y + coords[i * 3 + 1] * scale / InputSize * crop.Height,
                    Z = coords[i * 3 + 2]
                });
            }

            _prev = landmarks;
            DrawSkeleton(frame, landmarks);
            return landmarks;
        }

        private static Rect DefaultCrop(Size size)
        {
            int side = (int)(size.Height * 0.8);
            int x = Math.Clamp((int)(size.Width * 0.62) - side / 2, 0, size.Width - side);
            int y = (size.Height - side) / 2;
            return new Rect(x, y, side, side);
        }

        private static Rect CropFromLandmarks(List<Landmark> lm, Size size)
        {
            float minX = lm.Min(p => p.X), maxX = lm.Max(p => p.X);
            float minY = lm.Min(p => p.Y), maxY = lm.Max(p => p.Y);
            float cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;

            int side = (int)(Math.Max(maxX - minX, maxY - minY) * 1.9f);
            side = Math.Clamp(side, 120, Math.Min(size.Width, size.Height));

            int x = Math.Clamp((int)(cx - side / 2f), 0, size.Width - side);
            int y = Math.Clamp((int)(cy - side / 2f), 0, size.Height - side);
            return new Rect(x, y, side, side);
        }

        private static void DrawSkeleton(Mat frame, List<Landmark> lm)
        {
            var pts = lm.Select(p => new Point((int)p.X, (int)p.Y)).ToArray();
            foreach (var (a, b) in Connections)
                Cv2.Line(frame, pts[a], pts[b], new Scalar(0, 255, 0), 2);
            foreach (var p in pts)
                Cv2.Circle(frame, p, 4, new Scalar(0, 0, 255), -1);
        }

        public void Dispose() => _session.Dispose();
    }

    // ---------- 3. КЛАССИФИКАТОР ЖЕСТОВ ----------
    // Палец разогнут, если кончик дальше от запястья, чем средний сустав (PIP).
    // Большой палец не учитываем - его положение сильно зависит от ориентации руки.
    public class SimpleGestureClassifier : IGestureClassifier
    {
        private static readonly int[] Tips = { 8, 12, 16, 20 };
        private static readonly int[] Pips = { 6, 10, 14, 18 };

        public int LastExtendedCount { get; private set; }

        public HandGesture Classify(List<Landmark> lm)
        {
            LastExtendedCount = 0;
            if (lm == null || lm.Count < 21) return HandGesture.None;

            var wrist = lm[0];
            int extended = 0;
            for (int i = 0; i < 4; i++)
                if (Distance(wrist, lm[Tips[i]]) > Distance(wrist, lm[Pips[i]]) * 1.15f)
                    extended++;

            LastExtendedCount = extended;

            if (extended == 4) return HandGesture.OpenPalm;
            if (extended == 0) return HandGesture.Fist;
            return HandGesture.None;
        }

        private static float Distance(Landmark a, Landmark b) =>
            (float)Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));
    }

    // ---------- 4. ЭМУЛЯТОР ВВОДА (SendInput по скан-кодам) ----------
    public class WindowsInputSimulator : IInputSimulator
    {
        [StructLayout(LayoutKind.Sequential)]
        struct MOUSEINPUT { public int dx, dy; public uint mouseData, dwFlags, time; public IntPtr dwExtraInfo; }

        [StructLayout(LayoutKind.Sequential)]
        struct KEYBDINPUT { public ushort wVk, wScan; public uint dwFlags, time; public IntPtr dwExtraInfo; }

        // MOUSEINPUT обязателен: самый большой член union, иначе размер INPUT неверный и SendInput возвращает 0
        [StructLayout(LayoutKind.Explicit)]
        struct InputUnion
        {
            [FieldOffset(0)] public MOUSEINPUT mi;
            [FieldOffset(0)] public KEYBDINPUT ki;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct INPUT { public uint type; public InputUnion u; }

        [DllImport("user32.dll", SetLastError = true)]
        static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

        const uint INPUT_KEYBOARD = 1;
        const uint KEYEVENTF_KEYUP = 0x0002;
        const uint KEYEVENTF_SCANCODE = 0x0008;
        const ushort SC_Q = 0x10;
        const ushort SC_W = 0x11;

        public void SendKey(HandGesture gesture)
        {
            ushort scan = gesture == HandGesture.OpenPalm ? SC_W : SC_Q;
            Send(scan, KEYEVENTF_SCANCODE);
            Thread.Sleep(40);
            Send(scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP);
            Console.WriteLine($"[SendInput] {gesture} -> {(gesture == HandGesture.OpenPalm ? "W" : "Q")}");
        }

        private static void Send(ushort scan, uint flags)
        {
            var input = new INPUT
            {
                type = INPUT_KEYBOARD,
                u = new InputUnion { ki = new KEYBDINPUT { wVk = 0, wScan = scan, dwFlags = flags } }
            };
            uint sent = SendInput(1, new[] { input }, Marshal.SizeOf(typeof(INPUT)));
            if (sent == 0)
                Console.WriteLine($"SendInput failed, error {Marshal.GetLastWin32Error()}");
        }
    }

    // ---------- 5. КАМЕРА ----------
    public class OpenCvCameraCapture : ICameraCapture, IDisposable
    {
        private readonly VideoCapture _capture;

        public OpenCvCameraCapture(int cameraId = 0)
        {
            _capture = new VideoCapture(cameraId);
            if (!_capture.IsOpened()) throw new Exception("Камера не найдена.");
            _capture.Set(VideoCaptureProperties.FrameWidth, 960);
            _capture.Set(VideoCaptureProperties.FrameHeight, 540);
        }

        public bool ReadFrame(Mat frame)
        {
            if (!_capture.Read(frame) || frame.Empty()) return false;
            Cv2.Flip(frame, frame, FlipMode.Y); // зеркало
            return true;
        }

        public void Dispose() => _capture?.Dispose();
    }

    // ---------- 6. ПРИЛОЖЕНИЕ ----------
    public class GestureAssistantApp
    {
        private readonly ICameraCapture _camera;
        private readonly IHandDetector _detector;
        private readonly SimpleGestureClassifier _classifier;
        private readonly IInputSimulator _input;

        private readonly TimeSpan _cooldown = TimeSpan.FromSeconds(1.5);
        private const int StableFramesRequired = 4;

        private DateTime _lastAction = DateTime.MinValue;
        private HandGesture _candidate = HandGesture.None;
        private int _stableCount;

        public GestureAssistantApp(ICameraCapture camera, IHandDetector detector,
            SimpleGestureClassifier classifier, IInputSimulator input)
        {
            _camera = camera; _detector = detector; _classifier = classifier; _input = input;
        }

        public void Run()
        {
            using var window = new Window("Dota 2 Gesture Assistant");
            using var frame = new Mat();
            Console.WriteLine("Покажите руку в рамке справа. Esc - выход.");

            while (true)
            {
                if (!_camera.ReadFrame(frame)) break;

                var landmarks = _detector.DetectHands(frame);
                var gesture = _classifier.Classify(landmarks);

                if (gesture == _candidate) _stableCount++;
                else { _candidate = gesture; _stableCount = 1; }

                if (gesture != HandGesture.None
                    && _stableCount >= StableFramesRequired
                    && DateTime.Now - _lastAction > _cooldown)
                {
                    _input.SendKey(gesture);
                    _lastAction = DateTime.Now;
                }

                DrawStatus(frame, gesture, landmarks.Count > 0);
                window.ShowImage(frame);

                if (Cv2.WaitKey(1) == 27) break;
            }
        }

        private void DrawStatus(Mat frame, HandGesture g, bool handFound)
        {
            string text; Scalar color;
            if (!handFound) { text = "No hand"; color = new Scalar(0, 255, 255); }
            else switch (g)
                {
                    case HandGesture.Fist: text = "Fist -> Q"; color = new Scalar(0, 0, 255); break;
                    case HandGesture.OpenPalm: text = "OpenPalm -> W"; color = new Scalar(0, 255, 0); break;
                    default: text = "Hand (no gesture)"; color = new Scalar(255, 255, 0); break;
                }
            Cv2.PutText(frame, $"{text} | fingers up: {_classifier.LastExtendedCount}",
                new Point(20, 40), HersheyFonts.HersheySimplex, 0.8, color, 2);
        }
    }

    class Program
    {
        static void Main()
        {
            string modelPath = Path.Combine(AppContext.BaseDirectory, "hand_landmark.onnx");

            using var camera = new OpenCvCameraCapture();
            using var detector = new OnnxHandLandmarkDetector(modelPath);
            var classifier = new SimpleGestureClassifier();
            var input = new WindowsInputSimulator();

            new GestureAssistantApp(camera, detector, classifier, input).Run();
        }
    }
}