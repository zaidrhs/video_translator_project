import os
import sys
import whisper
import pysrt
import threading
import concurrent.futures
import argparse
from tqdm import tqdm
import requests
from moviepy.editor import VideoFileClip
try:
    from deep_translator import GoogleTranslator  # optional; may not be installed
    _HAVE_DEEP_TRANSLATOR = True
except Exception:
    _HAVE_DEEP_TRANSLATOR = False

# إضافة مسار ffmpeg إذا كان موجوداً في مجلد محلي
_PROJ_DIR = os.path.dirname(__file__)
_FFMPEG_BIN = os.path.join(_PROJ_DIR, "ffmpeg", "bin")
if os.path.isdir(_FFMPEG_BIN):
    os.environ["PATH"] = _FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")

class VideoTranslator:
    def __init__(self, input_path: str, model, transcribe_lock: threading.Lock, output_dir: str = "output", target_lang: str = "ar", translate_workers: int = None):
        self.input_path = input_path
        self.output_dir = output_dir
        self.video_name = os.path.splitext(os.path.basename(input_path))[0]
        self.audio_path = os.path.join(output_dir, f"{self.video_name}.mp3")
        self.subtitle_path = os.path.join(output_dir, f"{self.video_name}_{target_lang}.srt")
        self.model = model
        self.lock = transcribe_lock
        self.target_lang = target_lang
        # number of threads to use for per-segment translation
        if translate_workers and translate_workers > 0:
            self.translate_workers = translate_workers
        else:
            # sensible default: use up to 8 threads or 2*cpu
            cpu = (os.cpu_count() or 1)
            self.translate_workers = min(8, max(2, cpu * 2))
        
        os.makedirs(output_dir, exist_ok=True)

    def extract_audio(self):
        """استخراج الصوت من الفيديو"""
        print(f"--- Extracting Audio: {self.video_name} ---")
        try:
            video = VideoFileClip(self.input_path)
            video.audio.write_audiofile(self.audio_path, logger=None, bitrate="128k")
            video.close()
        except Exception as e:
            print(f"Error extracting audio for {self.video_name}: {e}")

    def translate_list(self, texts: list) -> list:
        """ترجمة قائمة النصوص باستخدام Google Translator المجاني"""
        print(f"--- Translating {len(texts)} segments to Arabic ---")
        # try to use deep_translator.GoogleTranslator (fast, no API key)
        try:
            from deep_translator import GoogleTranslator
            translator = GoogleTranslator(source='en', target=self.target_lang)
        except Exception:
            translator = None

        # parallelize translations per-segment to speed up network-bound work
        def _translate_one(text: str) -> str:
            if not text.strip():
                return ""
            if translator:
                try:
                    return translator.translate(text)
                except Exception:
                    pass

            # fallback via LibreTranslate HTTP API
            try:
                resp = requests.post(
                    "https://libretranslate.de/translate",
                    data={"q": text, "source": "en", "target": self.target_lang, "format": "text"},
                    timeout=20,
                )
                if resp.ok:
                    j = resp.json()
                    return j.get("translatedText") or j.get("translated_text") or text
            except Exception:
                pass
            return text

        translated_results = []
        # use ThreadPoolExecutor.map to preserve order of results
        max_workers = max(1, int(self.translate_workers))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as tpool:
            for res in tpool.map(_translate_one, texts):
                translated_results.append(res)

        return translated_results

    def process(self):
        # 1. استخراج الصوت
        if not os.path.exists(self.audio_path):
            self.extract_audio()

        # 2. تحويل الصوت لنص (Transcription)
        print(f"--- Transcribing: {self.video_name} ---")
        with self.lock:
            # استخدام fp16=False لضمان العمل على الأجهزة التي لا تدعم GPU بشكل كامل
            result = self.model.transcribe(self.audio_path, verbose=False, language="en")
        
        segments = result['segments']
        original_texts = [s['text'].strip() for s in segments]

        # 3. الترجمة (المجانية والجيدة)
        translated_texts = self.translate_list(original_texts)

        # 4. إنشاء ملف SRT
        print(f"--- Creating Subtitles: {self.video_name}_{self.target_lang}.srt ---")
        subs = pysrt.SubRipFile()
        
        for i, segment in enumerate(segments):
            start_time = self._format_time(segment['start'])
            end_time = self._format_time(segment['end'])
            
            # التأكد من اختيار النص المترجم
            text_content = translated_texts[i] if i < len(translated_texts) else original_texts[i]
            
            item = pysrt.SubRipItem(
                index=i + 1,
                start=pysrt.SubRipTime(hours=start_time[0], minutes=start_time[1], seconds=start_time[2], milliseconds=start_time[3]),
                end=pysrt.SubRipTime(hours=end_time[0], minutes=end_time[1], seconds=end_time[2], milliseconds=end_time[3]),
                text=text_content
            )
            subs.append(item)

        subs.save(self.subtitle_path, encoding='utf-8')
        print(f"--- DONE! Saved to: {self.subtitle_path} ---")

    def _format_time(self, seconds):
        """تحويل الثواني لتنسيق SRT بدقة ملي ثانية لضبط التزامن"""
        td = float(seconds)
        hours = int(td // 3600)
        minutes = int((td % 3600) // 60)
        secs = int(td % 60)
        msecs = int(round((td - int(td)) * 1000))
        if msecs == 1000: # معالجة حالات التقريب
            secs += 1
            msecs = 0
        return hours, minutes, secs, msecs

def main():
    parser = argparse.ArgumentParser(description="Free Video to Arabic Subtitles Translator")
    parser.add_argument("input_dir", nargs="?", default="input_videos", help="Folder containing videos")
    parser.add_argument("--model", default="base", help="Whisper model (tiny, base, small, medium)")
    parser.add_argument("--workers", type=int, default=2, help="Number of videos to process at once")
    parser.add_argument("--translate-workers", type=int, default=None, help="Number of threads to use for per-segment translation")
    args = parser.parse_args()

    # إنشاء المجلدات إذا لم تكن موجودة
    if not os.path.exists(args.input_dir) and not os.path.isfile(args.input_dir):
        os.makedirs(args.input_dir, exist_ok=True)
        print(f"Please put your videos in the '{args.input_dir}' folder.")
        return

    # جمع الفيديوهات
    if os.path.isfile(args.input_dir):
        videos = [args.input_dir]
    else:
        videos = [os.path.join(args.input_dir, f) for f in os.listdir(args.input_dir) 
                  if f.lower().endswith((".mp4", ".mkv", ".mov", ".avi"))]

    if not videos:
        print("No videos found to process.")
        return

    print(f"--- Loading Whisper Model ({args.model}) ---")
    model = whisper.load_model(args.model)
    transcribe_lock = threading.Lock()

    # معالجة الفيديوهات واحداً تلو الآخر
    print(f"--- Processing {len(videos)} video(s) ---")
    for idx, v in enumerate(videos, 1):
        print(f"\n[{idx}/{len(videos)}] Processing: {os.path.basename(v)}")
        vt = VideoTranslator(v, model, transcribe_lock, translate_workers=args.translate_workers)
        vt.process()
        print(f"[{idx}/{len(videos)}] Completed: {os.path.basename(v)}\n")

if __name__ == "__main__":
    main()