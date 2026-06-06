from __future__ import annotations

import base64
import platform
import subprocess
from pathlib import Path
from typing import Any, Optional, Tuple

from app.config import Settings


class OCRClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._paddle = None

    def extract_text(self, image_path: Path) -> Tuple[str, Optional[str]]:
        if self.settings.ocr_engine == "none":
            return "", "OCR is disabled by OCR_ENGINE=none."

        warnings = []
        if self.settings.ocr_engine in {"auto", "paddle"}:
            text, warning = self._extract_with_paddle(image_path)
            if text:
                return text, warning
            if warning:
                warnings.append(warning)

        if self.settings.ocr_engine == "auto":
            text, warning = self._extract_with_rapidocr(image_path)
            if text:
                return text, warning
            if warning:
                warnings.append(warning)

        if self.settings.ocr_engine in {"auto", "tesseract"}:
            text, warning = self._extract_with_tesseract(image_path)
            if text:
                return text, warning
            if warning:
                warnings.append(warning)

        if self.settings.ocr_engine == "auto":
            text, warning = self._extract_with_windows_ocr(image_path)
            if text:
                return text, warning
            if warning:
                warnings.append(warning)

        return "", "OCR unavailable. " + " ".join(warnings)

    def _extract_with_paddle(self, image_path: Path) -> Tuple[str, Optional[str]]:
        try:
            if self._paddle is None:
                from paddleocr import PaddleOCR  # type: ignore

                self._paddle = self._create_paddle_ocr(PaddleOCR)
            try:
                result = self._paddle.ocr(str(image_path), cls=True)
            except TypeError:
                result = self._paddle.ocr(str(image_path))
            texts = self._collect_paddle_text(result)
            return "\n".join(texts).strip(), None
        except Exception as exc:
            return "", f"PaddleOCR failed: {exc}"

    def _extract_with_rapidocr(self, image_path: Path) -> Tuple[str, Optional[str]]:
        try:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
            except Exception:
                from rapidocr import RapidOCR  # type: ignore

            engine = RapidOCR()
            result, _ = engine(str(image_path))
            texts = []
            for item in result or []:
                if len(item) >= 2 and str(item[1]).strip():
                    texts.append(str(item[1]).strip())
            return "\n".join(texts).strip(), None
        except Exception as exc:
            return "", f"RapidOCR failed: {exc}"

    @staticmethod
    def _create_paddle_ocr(factory: Any) -> Any:
        configs = (
            {"use_textline_orientation": True, "lang": "ch"},
            {"use_angle_cls": True, "lang": "ch", "show_log": False},
            {"use_angle_cls": True, "lang": "ch"},
            {"lang": "ch"},
        )
        last_error: Exception | None = None
        for config in configs:
            try:
                return factory(**config)
            except Exception as exc:
                last_error = exc
        if last_error:
            raise last_error
        return factory()

    def _collect_paddle_text(self, value: Any) -> list[str]:
        texts: list[str] = []

        def walk(node: Any) -> None:
            if node is None:
                return
            if isinstance(node, dict):
                for key in ("rec_texts", "texts"):
                    item = node.get(key)
                    if isinstance(item, list):
                        texts.extend(str(text) for text in item if str(text).strip())
                for key in ("text", "rec_text"):
                    item = node.get(key)
                    if isinstance(item, str) and item.strip():
                        texts.append(item)
                if texts:
                    return
                for item in node.values():
                    walk(item)
                return
            if isinstance(node, (list, tuple)):
                if len(node) == 2 and isinstance(node[0], str) and isinstance(node[1], (int, float)):
                    texts.append(node[0])
                    return
                for item in node:
                    walk(item)

        walk(value)
        return [text.strip() for text in texts if text and text.strip()]

    def _extract_with_tesseract(self, image_path: Path) -> Tuple[str, Optional[str]]:
        try:
            import pytesseract  # type: ignore
            from PIL import Image  # type: ignore

            if self.settings.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_cmd
            image = Image.open(image_path)
            candidates = [image]
            gray = image.convert("L")
            candidates.append(gray)
            candidates.append(gray.point(lambda pixel: 255 if pixel > 180 else 0))
            if image.width < 1400:
                candidates.extend(item.resize((item.width * 2, item.height * 2)) for item in list(candidates))

            errors = []
            for candidate in candidates:
                for lang in ("chi_sim+eng", "eng", ""):
                    try:
                        text = pytesseract.image_to_string(candidate, lang=lang or None)
                        if text.strip():
                            return text.strip(), None
                    except Exception as exc:
                        errors.append(str(exc))
            return "", "Tesseract OCR produced no text. " + " ".join(errors[-2:])
        except Exception as exc:
            return "", f"Tesseract OCR failed: {exc}"

    def _extract_with_windows_ocr(self, image_path: Path) -> Tuple[str, Optional[str]]:
        if platform.system().lower() != "windows":
            return "", "Windows OCR skipped: not running on Windows."
        script = rf"""
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Path = '{str(image_path).replace("'", "''")}'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.FileAccessMode, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$script:AsTaskMethod = [System.WindowsRuntimeSystemExtensions].GetMethods() |
  Where-Object {{
    $_.Name -eq 'AsTask' -and
    $_.IsGenericMethodDefinition -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
  }} |
  Select-Object -First 1

if ($null -eq $script:AsTaskMethod) {{
  throw "Cannot find WindowsRuntime AsTask(IAsyncOperation<T>) helper."
}}

function Await-Operation($AsyncOperation, [Type]$ResultType) {{
  $task = $script:AsTaskMethod.MakeGenericMethod($ResultType).Invoke($null, @($AsyncOperation))
  $task.Wait() | Out-Null
  if ($task.IsFaulted) {{
    throw $task.Exception
  }}
  return $task.Result
}}

$file = Await-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Path)) ([Windows.Storage.StorageFile])
$stream = Await-Operation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await-Operation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

if ($bitmap.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Gray8) {{
  $bitmap = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert($bitmap, [Windows.Graphics.Imaging.BitmapPixelFormat]::Gray8)
}}

$engine = $null
foreach ($tag in @("zh-CN", "en-US")) {{
  try {{
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($tag))
    if ($null -ne $engine) {{ break }}
  }} catch {{}}
}}
if ($null -eq $engine) {{
  $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}}
if ($null -eq $engine) {{
  foreach ($language in [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages) {{
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
    if ($null -ne $engine) {{ break }}
  }}
}}
if ($null -eq $engine) {{
  throw "No Windows OCR language is available. Install an OCR language pack in Windows Settings."
}}
$result = Await-Operation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$lines = @()
foreach ($line in $result.Lines) {{
  $words = @()
  foreach ($word in $line.Words) {{
    $words += $word.Text
  }}
  if ($words.Count -gt 0) {{
    $lines += ($words -join " ")
  }}
}}
$text = ($lines -join [Environment]::NewLine).Trim()
if ([string]::IsNullOrWhiteSpace($text)) {{
  $text = $result.Text
}}
$text
"""
        encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
                capture_output=True,
                text=True,
                timeout=45,
                encoding="utf-8",
                errors="ignore",
            )
        except Exception as exc:
            return "", f"Windows OCR failed: {exc}"
        if result.returncode != 0:
            return "", f"Windows OCR failed: {result.stderr.strip() or result.stdout.strip()}"
        return result.stdout.strip(), None
