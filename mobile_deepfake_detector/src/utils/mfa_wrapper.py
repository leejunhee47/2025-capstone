"""
Montreal Forced Aligner (MFA) Wrapper for Korean Phoneme Alignment

This module provides a Python wrapper for MFA to extract accurate phoneme-level
timestamps from Korean audio/video files.

MFA provides precise forced alignment using acoustic models, solving the problem
of uniform distribution assumption in the original phoneme extraction approach.

Requirements:
- montreal-forced-aligner installed (conda install -c conda-forge montreal-forced-aligner)
- Korean acoustic model (korean_mfa)
- Korean dictionary (korean_mfa)
"""

import os
import tempfile
import shutil
import librosa
import numpy as np
from scipy.io import wavfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging
import warnings
warnings.filterwarnings('ignore')

# IPA to Jamo conversion
from .ipa_to_jamo import convert_ipa_list_to_jamo, get_jamo_statistics

# TextGrid 파싱
try:
    from praatio import textgrid
except ImportError as e:
    raise ImportError(
        "praatio가 설치되지 않았습니다. MFA 설치 시 함께 설치됩니다.\n"
        "누락된 경우: pip install praatio"
    ) from e

# ASR (Whisper)
try:
    from transformers import WhisperProcessor, WhisperForConditionalGeneration, GenerationConfig
    import torch
except ImportError as e:
    raise ImportError(
        "필수 라이브러리가 설치되지 않았습니다. 실행:\n"
        "pip install transformers torch"
    ) from e


class MFAWrapper:
    """
    Wrapper for Montreal Forced Aligner (MFA)

    Provides accurate phoneme-level timestamps by performing forced alignment
    between audio and transcription using acoustic models.
    """

    def __init__(
        self,
        acoustic_model: str = "korean_mfa",
        dictionary: str = "korean_mfa",
        whisper_model: str = "SungBeom/whisper-small-ko"
    ):
        """
        Initialize MFA wrapper

        Args:
            acoustic_model: MFA acoustic model name (downloaded via mfa model download)
            dictionary: MFA dictionary name (downloaded via mfa model download)
            whisper_model: HuggingFace Whisper model for transcription
        """
        self.logger = logging.getLogger(__name__)
        # Allow environment variables to override resource identifiers so that
        # contributors can point to real files downloaded via `mfa model download`
        self.acoustic_model = os.environ.get("MFA_ACOUSTIC_PATH", acoustic_model)
        self.dictionary = os.environ.get("MFA_DICTIONARY_PATH", dictionary)
        if self.acoustic_model != acoustic_model:
            self.logger.info(
                f"Using MFA acoustic model override from MFA_ACOUSTIC_PATH: {self.acoustic_model}"
            )
        if self.dictionary != dictionary:
            self.logger.info(
                f"Using MFA dictionary override from MFA_DICTIONARY_PATH: {self.dictionary}"
            )

        # Check if MFA is installed
        self._check_mfa_installation()

        # Resolve actual filesystem paths for MFA resources. When using the CLI,
        # model names such as "korean_mfa" are resolved automatically, but the
        # Python API requires explicit paths.
        # Use self.acoustic_model and self.dictionary (which may be overridden by env vars)
        self.acoustic_model_path = self._resolve_model_resource(
            self.acoustic_model,
            resource_type="acoustic"
        )
        self.dictionary_path = self._resolve_model_resource(
            self.dictionary,
            resource_type="dictionary"
        )

        self._validate_resource_path(self.acoustic_model_path, "acoustic model")
        self._validate_resource_path(self.dictionary_path, "dictionary")

        # Initialize Whisper for transcription (PyTorch only)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"Loading Whisper ASR model: {whisper_model} on {device}")

        # Load Whisper model with proper generation config
        from transformers import WhisperProcessor, WhisperForConditionalGeneration, GenerationConfig

        self.whisper_processor = WhisperProcessor.from_pretrained(whisper_model)
        self.whisper_model = WhisperForConditionalGeneration.from_pretrained(whisper_model).to(device)

        # Update generation config from base model to fix outdated config
        base_config = GenerationConfig.from_pretrained("openai/whisper-small")
        self.whisper_model.generation_config = base_config

        self.device = device
        self.logger.info("MFA wrapper initialized")

    def _check_mfa_installation(self):
        """MFA 설치 확인 (Python import로 직접 확인)"""
        import sys
        import os

        # sox를 위해 conda 환경의 Library/bin을 PATH에 추가
        if hasattr(sys, 'prefix'):
            lib_bin = os.path.join(sys.prefix, 'Library', 'bin')
            if os.path.exists(lib_bin) and lib_bin not in os.environ.get('PATH', ''):
                os.environ['PATH'] = lib_bin + os.pathsep + os.environ.get('PATH', '')
                self.logger.info(f"Added {lib_bin} to PATH for sox")

        try:
            # MFA Python API를 직접 import하여 설치 확인
            import montreal_forced_aligner
            self.logger.info(f"MFA 모듈 로드 성공")
        except ImportError as e:
            self.logger.warning(f"MFA import 실패, 계속 진행: {e}")
            # 에러를 발생시키지 않음, alignment 시 재확인됨
            pass

    def align_video_segmented(self, video_path: str) -> Dict:
        """
        Whisper 타임스탬프를 사용하여 세그먼트별로 MFA 정렬 수행 (긴 오디오 대응)

        Args:
            video_path: Path to video file

        Returns:
            dict: {
                'transcription': "안녕하세요 ...",
                'phonemes': ['ㅇ', 'ㅏ', 'ㄴ', ...],
                'intervals': [(0.0, 0.12), (0.12, 0.18), ...],
                'words': [('안녕', 0.0, 0.5), ...],
                'duration': 12.3
            }
        """
        video_path = Path(video_path)
        self.logger.info(f"Processing video with segmented alignment: {video_path.name}")

        # Step 1: Extract audio
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            audio_path = temp_dir / "audio.wav"

            self.logger.info("Step 1/3: Extracting audio from video...")
            audio, sr = self._extract_audio(video_path, audio_path)
            duration = len(audio) / sr

            # Step 2: VAD-based speech segmentation + Whisper transcription
            self.logger.info("Step 2/3: Detecting speech segments with VAD and transcribing...")

            # 2a. Use VAD to detect speech segments
            vad_segments = self._detect_speech_segments_vad(audio, sr)

            if not vad_segments:
                self.logger.warning("No speech segments detected by VAD. Falling back to non-segmented alignment.")
                return self.align_video(video_path)

            # 2b. Transcribe the full audio once (without timestamps)
            self.logger.info("Transcribing full audio with Whisper...")
            full_transcription = self._transcribe_audio_simple(audio, sr)

            # 2c. Assign transcriptions to VAD segments
            segments = self._assign_transcriptions_to_vad_segments(
                vad_segments, full_transcription, audio, sr
            )

            if not segments:
                self.logger.warning("Failed to assign transcriptions to VAD segments. Falling back to non-segmented alignment.")
                return self.align_video(video_path)

            # Step 3: MFA alignment for all segments (BATCH PROCESSING - PARALLEL!)
            self.logger.info(f"Step 3/3: Running BATCH MFA on {len(segments)} segments (with num_jobs parallelization)...")

            # 배치 처리로 모든 세그먼트를 한 번에 처리 (여기서 num_jobs=8이 작동!)
            segment_results = self._align_all_segments_batch(segments, audio, sr, temp_dir)

            # 결과 병합
            all_phonemes = []
            all_intervals = []
            all_words = []
            full_transcription = ""

            # 중복 방지용 set (세그먼트 간 중복 체크)
            seen_word_keys = set()
            seen_phoneme_keys = set()

            for i, segment_result in enumerate(segment_results):
                if segment_result is None:
                    self.logger.warning(f"  Segment {i+1} failed or was skipped")
                    continue

                self.logger.info(f"  Merging segment {i+1}: {len(segment_result['words'])} words, {len(segment_result['phonemes'])} phonemes")

                # DEBUG: 학문이나 포함 여부 확인
                hakmoona_words = [w for w in segment_result['words'] if '학문이나' in w[0]]
                if hakmoona_words:
                    self.logger.info(f"    DEBUG: 학문이나 포함됨: {hakmoona_words}")

                # 단어 병합 (중복 체크)
                words_added = 0
                for word, start, end in segment_result['words']:
                    word_key = (word, round(start, 3), round(end, 3))
                    if word_key not in seen_word_keys:
                        seen_word_keys.add(word_key)
                        all_words.append((word, round(start, 3), round(end, 3)))
                        words_added += 1
                    else:
                        self.logger.warning(f"    세그먼트 병합 시 중복 단어 스킵: {word} ({start:.3f}s, {end:.3f}s)")

                # 음소 병합 (중복 체크)
                phonemes_added = 0
                for phoneme, (start, end) in zip(segment_result['phonemes'], segment_result['intervals']):
                    phoneme_key = (phoneme, round(start, 3), round(end, 3))
                    if phoneme_key not in seen_phoneme_keys:
                        seen_phoneme_keys.add(phoneme_key)
                        all_phonemes.append(phoneme)
                        all_intervals.append((round(start, 3), round(end, 3)))
                        phonemes_added += 1

                self.logger.debug(f"    Added {words_added}/{len(segment_result['words'])} words, {phonemes_added}/{len(segment_result['phonemes'])} phonemes")
                full_transcription += segments[i]['text'] + " "

            # DEBUG: 결과 저장
            debug_dir = Path("debug_textgrids")
            debug_dir.mkdir(exist_ok=True)
            debug_audio_path = debug_dir / f"{video_path.stem}_mfa.wav"
            shutil.copy(audio_path, debug_audio_path)
            self.logger.info(f"DEBUG: Audio 파일 저장됨 → {debug_audio_path}")

            # DEBUG: 통합 TextGrid 생성 및 저장
            if all_phonemes:
                self._save_combined_textgrid(
                    all_phonemes, all_intervals, all_words, duration,
                    debug_dir / f"{video_path.stem}_mfa.TextGrid"
                )

            # 음소 시간대 분포 확인
            if all_intervals:
                time_ranges = [(int(start // 10) * 10, int(end // 10) * 10) for start, end in all_intervals]
                covered_ranges = sorted(set([r[0] for r in time_ranges]))
                self.logger.info(f"음소가 추출된 시간대 (10초 단위): {covered_ranges}")
                self.logger.info(f"마지막 음소 시간: {all_intervals[-1][1]:.2f}s")

            result = {
                'transcription': full_transcription.strip(),
                'phonemes': all_phonemes,
                'intervals': all_intervals,
                'words': all_words,
                'duration': duration
            }

            self.logger.info(f"Segmented MFA alignment complete: {len(all_phonemes)} phonemes extracted")
            return result

    def _align_segment(self, audio: any, sr: int, text: str, work_dir: Path, time_offset: float) -> Dict:
        """
        단일 세그먼트에 대해 MFA 정렬 수행

        Args:
            audio: 세그먼트 오디오
            sr: Sample rate
            text: 세그먼트 텍스트
            work_dir: 작업 디렉토리
            time_offset: 전체 오디오에서의 시작 시간

        Returns:
            dict: {'phonemes': [...], 'intervals': [...], 'words': [...]}
        """
        work_dir.mkdir(exist_ok=True)

        # 세그먼트 오디오 저장
        audio_path = work_dir / "segment.wav"
        audio_int16 = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
        wavfile.write(str(audio_path), sr, audio_int16)

        # MFA 정렬
        # 각 세그먼트마다 고유한 corpus 디렉토리 사용 (MFA 글로벌 캐싱 문제 방지)
        segment_id = work_dir.name  # "segment_0", "segment_1", etc.
        corpus_dir = work_dir / f"corpus_{segment_id}"  # corpus_segment_0, corpus_segment_1, etc.
        speaker_dir = corpus_dir / "speaker"
        speaker_dir.mkdir(parents=True, exist_ok=True)

        # 각 세그먼트마다 고유한 파일명 사용
        wav_file = speaker_dir / f"{segment_id}.wav"
        lab_file = speaker_dir / f"{segment_id}.lab"

        shutil.copy(audio_path, wav_file)
        lab_file.write_text(text, encoding='utf-8')

        # DEBUG: MFA에 전달되는 텍스트와 파일명 로그
        text_words = text.split()
        self.logger.info(f"DEBUG [MFA Input]: segment={segment_id}, text_length={len(text)}, word_count={len(text_words)}")
        self.logger.info(f"DEBUG [MFA Input Text]: {text[:200]}...")  # 처음 200자만 출력
        self.logger.info(f"DEBUG [MFA Input Words]: {text_words[:10]}...")  # 처음 10단어만 출력
        self.logger.info(f"DEBUG [MFA Files]: wav={wav_file.name}, lab={lab_file.name}")
        self.logger.info(f"DEBUG [MFA Corpus]: {corpus_dir}")  # Corpus 경로도 출력

        output_dir = work_dir / "output"

        # MFA 캐시 강제 삭제 (캐싱 문제 방지)
        if output_dir.exists():
            self.logger.info(f"DEBUG [Cache]: Deleting existing output_dir to force fresh alignment")
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self._run_mfa_align(corpus_dir, output_dir)

        # TextGrid 파싱
        textgrid_files = list(output_dir.glob("**/*.TextGrid"))
        if not textgrid_files:
            raise RuntimeError(f"TextGrid not found for segment")

        segment_result = self._parse_textgrid(textgrid_files[0], text, len(audio) / sr)

        # DEBUG: MFA가 반환한 결과 로그
        result_words = [w[0] for w in segment_result['words']]
        self.logger.info(f"DEBUG [MFA Output]: segment={segment_id}, word_count={len(result_words)}")
        self.logger.info(f"DEBUG [MFA Output Words]: {result_words[:10]}...")  # 처음 10단어만 출력
        if "학문이나" in result_words:
            self.logger.warning(f"DEBUG [MFA Output]: '학문이나' found in segment {segment_id} at index {result_words.index('학문이나')}")

        # 타임스탬프를 전체 오디오 기준으로 조정
        adjusted_intervals = [
            (start + time_offset, end + time_offset)
            for start, end in segment_result['intervals']
        ]

        adjusted_words = [
            (word, start + time_offset, end + time_offset)
            for word, start, end in segment_result['words']
        ]

        return {
            'phonemes': segment_result['phonemes'],
            'intervals': adjusted_intervals,
            'words': adjusted_words
        }

    def _align_all_segments_batch(
        self,
        segments: List[Dict],
        audio: np.ndarray,
        sr: int,
        temp_dir: Path
    ) -> List[Dict]:
        """
        모든 VAD 세그먼트를 배치로 한 번에 MFA 처리 (병렬화)

        Args:
            segments: VAD segments with 'start', 'end', 'text'
            audio: Full audio waveform
            sr: Sample rate
            temp_dir: Temporary directory

        Returns:
            List of segment results: [{'phonemes': [...], 'intervals': [...], 'words': [...]}, ...]
        """
        self.logger.info(f"🚀 Batch MFA processing: {len(segments)} segments (parallel with num_jobs)")

        # 1. 배치 corpus 디렉토리 생성
        corpus_dir = temp_dir / "batch_corpus"
        speaker_dir = corpus_dir / "speaker"
        speaker_dir.mkdir(parents=True, exist_ok=True)

        # 2. 각 세그먼트를 개별 WAV + LAB 파일로 저장
        segment_files = []
        for i, segment in enumerate(segments):
            # 세그먼트 오디오 추출
            start_sample = int(segment['start'] * sr)
            end_sample = int(segment['end'] * sr)
            segment_audio = audio[start_sample:end_sample]

            # 너무 짧은 세그먼트는 스킵
            if len(segment_audio) < sr * 0.1:  # 0.1초 미만
                self.logger.warning(f"  Segment {i+1} too short ({len(segment_audio)/sr:.2f}s), skipping")
                segment_files.append(None)
                continue

            # WAV 파일 저장
            wav_path = speaker_dir / f"seg_{i:03d}.wav"
            audio_int16 = np.int16(np.clip(segment_audio, -1.0, 1.0) * 32767)
            wavfile.write(str(wav_path), sr, audio_int16)

            # LAB 파일 저장 (MFA는 .lab 확장자 사용)
            lab_path = speaker_dir / f"seg_{i:03d}.lab"
            lab_path.write_text(segment['text'], encoding='utf-8')

            segment_files.append({
                'index': i,
                'wav': wav_path,
                'lab': lab_path,
                'start': segment['start'],
                'text': segment['text']
            })

            self.logger.debug(f"  Segment {i+1}: {segment['start']:.2f}s-{segment['end']:.2f}s → {wav_path.name}")

        # 3. 단 한 번의 MFA 호출로 모든 세그먼트 처리 (여기서 num_jobs=8이 작동!)
        output_dir = temp_dir / "batch_output"
        output_dir.mkdir(exist_ok=True)

        self.logger.info(f"  Running MFA align on {corpus_dir} (num_jobs will parallelize!)")
        self._run_mfa_align(corpus_dir, output_dir)

        # 4. 각 세그먼트의 TextGrid 결과 파싱
        results = []
        for seg_file in segment_files:
            if seg_file is None:
                results.append(None)
                continue

            i = seg_file['index']
            tg_path = output_dir / "speaker" / f"seg_{i:03d}.TextGrid"

            if not tg_path.exists():
                self.logger.warning(f"  Segment {i+1} TextGrid not found: {tg_path}")
                results.append(None)
                continue

            # TextGrid 파싱
            duration = (segments[i]['end'] - segments[i]['start'])
            segment_result = self._parse_textgrid(tg_path, seg_file['text'], duration)

            # 타임스탬프를 전체 오디오 기준으로 조정
            time_offset = seg_file['start']
            adjusted_intervals = [
                (start + time_offset, end + time_offset)
                for start, end in segment_result['intervals']
            ]
            adjusted_words = [
                (word, start + time_offset, end + time_offset)
                for word, start, end in segment_result['words']
            ]

            results.append({
                'phonemes': segment_result['phonemes'],
                'intervals': adjusted_intervals,
                'words': adjusted_words
            })

            self.logger.debug(f"  Segment {i+1}: {len(segment_result['phonemes'])} phonemes, {len(segment_result['words'])} words")

        successful = sum(1 for r in results if r is not None)
        self.logger.info(f"✅ Batch MFA complete: {successful}/{len(segments)} segments processed successfully")

        return results

    def align_video(self, video_path: str) -> Dict:
        """
        Extract phoneme-level timestamps from video using forced alignment

        Args:
            video_path: Path to video file

        Returns:
            dict: {
                'transcription': "안녕하세요",
                'phonemes': ['ㅇ', 'ㅏ', 'ㄴ', ...],
                'intervals': [(0.0, 0.12), (0.12, 0.18), ...],
                'words': [('안녕', 0.0, 0.5), ('하세요', 0.6, 1.2)],
                'duration': 12.3
            }
        """
        video_path = Path(video_path)
        self.logger.info(f"Processing video: {video_path.name}")

        # Create temporary directory for MFA processing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)

            # Step 1: Extract audio from video
            self.logger.info("Step 1/4: Extracting audio from video...")
            audio_path = temp_dir / "audio.wav"
            audio, sr = self._extract_audio(video_path, audio_path)
            duration = len(audio) / sr

            # Step 2: Transcribe audio with Whisper
            self.logger.info("Step 2/4: Transcribing audio with Whisper...")
            transcription = self._transcribe_audio(audio, sr)

            # Step 3: Prepare MFA input files
            self.logger.info("Step 3/4: Preparing MFA input files...")
            corpus_dir = temp_dir / "corpus"
            corpus_dir.mkdir()

            # MFA expects: corpus_dir/speaker_name/audio.wav + audio.lab
            speaker_dir = corpus_dir / "speaker"
            speaker_dir.mkdir()

            # Copy audio
            shutil.copy(audio_path, speaker_dir / "audio.wav")

            # Write transcription (.lab extension required by MFA)
            (speaker_dir / "audio.lab").write_text(transcription, encoding='utf-8')

            # Step 4: Run MFA alignment
            self.logger.info("Step 4/4: Running MFA forced alignment...")
            output_dir = temp_dir / "output"
            self._run_mfa_align(corpus_dir, output_dir)

            # Step 5: Parse TextGrid output
            self.logger.info("Parsing TextGrid output...")

            # MFA가 TextGrid 파일을 저장하는 실제 위치 찾기
            # 가능한 경로들을 시도
            possible_paths = [
                output_dir / "speaker" / "audio.TextGrid",
                output_dir / "audio.TextGrid",
                output_dir / "corpus" / "speaker" / "audio.TextGrid",
            ]

            # 모든 .TextGrid 파일 찾기 (fallback)
            import glob
            textgrid_files = list(output_dir.glob("**/*.TextGrid"))

            textgrid_path = None
            for path in possible_paths:
                if path.exists():
                    textgrid_path = path
                    self.logger.info(f"Found TextGrid at: {textgrid_path}")
                    break

            if textgrid_path is None and textgrid_files:
                textgrid_path = textgrid_files[0]
                self.logger.info(f"Found TextGrid via glob: {textgrid_path}")

            if textgrid_path is None:
                self.logger.error(f"Output directory contents: {list(output_dir.rglob('*'))}")
                raise RuntimeError(f"MFA alignment failed. TextGrid not found in {output_dir}")

            result = self._parse_textgrid(textgrid_path, transcription, duration)

            # DEBUG: TextGrid 파일 및 오디오를 영구 저장 (디버깅용)
            debug_dir = Path("debug_textgrids")
            debug_dir.mkdir(exist_ok=True)
            debug_textgrid_path = debug_dir / f"{video_path.stem}_mfa.TextGrid"
            debug_audio_path = debug_dir / f"{video_path.stem}_mfa.wav"

            shutil.copy(textgrid_path, debug_textgrid_path)
            shutil.copy(audio_path, debug_audio_path)

            self.logger.info(f"DEBUG: TextGrid 파일 저장됨 → {debug_textgrid_path}")
            self.logger.info(f"DEBUG: Audio 파일 저장됨 → {debug_audio_path}")

        self.logger.info(f"MFA alignment complete: {len(result['phonemes'])} phonemes extracted")
        return result

    def _extract_audio(
        self,
        video_path: Path,
        output_path: Path
    ) -> Tuple[any, int]:
        """
        Extract audio from video and save as WAV

        Args:
            video_path: Path to video file
            output_path: Path to save WAV file

        Returns:
            audio: Audio waveform
            sr: Sample rate
        """
        # Load audio from video (librosa can handle video files)
        audio, sr = librosa.load(str(video_path), sr=16000, mono=True)

        # Save as WAV for MFA (MFA requires WAV files)
        # Convert float32 [-1, 1] to int16 [-32768, 32767]
        audio_int16 = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
        wavfile.write(str(output_path), sr, audio_int16)

        self.logger.info(f"Audio extracted: {len(audio)/sr:.2f}s @ {sr}Hz")
        return audio, sr

    def _transcribe_audio(self, audio: any, sr: int) -> str:
        """
        Transcribe audio using Whisper

        Args:
            audio: Audio waveform
            sr: Sample rate

        Returns:
            transcription: Korean text
        """
        # Whisper transcription (text only, no timestamps)
        # MFA will provide accurate phoneme-level timestamps later

        # Process audio with Whisper processor
        input_features = self.whisper_processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt"
        ).input_features.to(self.device)

        # Generate transcription
        # Set language token for Korean
        forced_decoder_ids = self.whisper_processor.get_decoder_prompt_ids(
            language="korean",
            task="transcribe"
        )

        predicted_ids = self.whisper_model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids
        )

        # Decode to text
        transcription = self.whisper_processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0].strip()

        self.logger.info(f"Transcription: {transcription}")
        return transcription

    def _detect_speech_segments_vad(self, audio: any, sr: int) -> List[Dict]:
        """
        Silero VAD를 사용하여 음성 구간 감지

        Args:
            audio: Audio waveform
            sr: Sample rate

        Returns:
            segments: [{'start': 0.0, 'end': 3.5}, ...]
        """
        import torch

        # Silero VAD 로드 (torch hub)
        self.logger.info("Loading Silero VAD model...")
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )

        (get_speech_timestamps, _, read_audio, *_) = utils

        # VAD는 16kHz를 기대함
        if sr != 16000:
            import librosa
            audio_16k = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        else:
            audio_16k = audio

        # torch tensor로 변환
        audio_tensor = torch.from_numpy(audio_16k).float()

        # VAD 파라미터
        vad_threshold = 0.5  # 깨끗한 음성 최대 감지 (배경음 없는 영상에 최적화, 2025-10-28)
        vad_min_silence = 2000  # 1500 → 2000: 세그먼트 병합 강화 (2025-10-28 최적화)

        self.logger.info(f"[VAD] threshold={vad_threshold}, min_silence={vad_min_silence}ms")

        # 음성 구간 타임스탬프 추출
        speech_timestamps = get_speech_timestamps(
            audio_tensor,
            model,
            sampling_rate=16000,
            threshold=vad_threshold,
            min_speech_duration_ms=250,  # 최소 음성 길이 (ms)
            min_silence_duration_ms=vad_min_silence,
            speech_pad_ms=30  # 음성 앞뒤 패딩 (ms)
        )

        # 초 단위로 변환
        segments = []
        for ts in speech_timestamps:
            start_sec = ts['start'] / 16000.0
            end_sec = ts['end'] / 16000.0
            segments.append({
                'start': start_sec,
                'end': end_sec
            })

        self.logger.info(f"Silero VAD detected {len(segments)} speech segments")
        for i, seg in enumerate(segments[:10]):  # 처음 10개만 로그
            duration = seg['end'] - seg['start']
            self.logger.info(f"  Segment {i+1}: {seg['start']:.2f}s - {seg['end']:.2f}s (duration: {duration:.2f}s)")

        if len(segments) > 10:
            self.logger.info(f"  ... and {len(segments) - 10} more segments")

        return segments

    def _transcribe_audio_simple(self, audio: any, sr: int) -> str:
        """
        Whisper로 단순 전사 수행 (타임스탬프 없이)

        Args:
            audio: Audio waveform
            sr: Sample rate

        Returns:
            str: Full transcription text
        """
        # Whisper 입력 준비
        inputs = self.whisper_processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt"
        ).input_features.to(self.device)

        # 전사 생성
        with torch.no_grad():
            generated_ids = self.whisper_model.generate(
                inputs,
                language="korean",
                task="transcribe",
                max_length=448,
            )

        # 텍스트 디코딩
        transcription = self.whisper_processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        self.logger.info(f"Whisper transcription: {transcription[:100]}...")
        return transcription.strip()

    def _assign_transcriptions_to_vad_segments(
        self, vad_segments: List[Dict], full_text: str, audio: any, sr: int
    ) -> List[Dict]:
        """
        VAD 세그먼트에 전사 텍스트 할당 (최적화 버전)

        전체 전사 텍스트를 공백으로 분할하여 VAD 타임스탬프에 균등 배분합니다.
        이전 방식(각 세그먼트마다 Whisper 재실행)보다 5-10배 빠릅니다.

        Args:
            vad_segments: VAD로 감지된 음성 구간들
            full_text: 전체 전사 텍스트 (이미 한 번 Whisper로 전사됨)
            audio: 전체 오디오 (사용 안 함, 호환성 유지)
            sr: Sample rate (사용 안 함, 호환성 유지)

        Returns:
            segments: [{'start': 0.0, 'end': 3.5, 'text': '안녕하세요'}, ...]
        """
        segments = []

        # 전체 전사 텍스트를 단어로 분할
        words = full_text.strip().split()

        if not words:
            self.logger.warning("No words in full transcription")
            return segments

        # VAD 세그먼트 개수만큼 단어를 균등 분배
        # 각 세그먼트는 duration에 비례하여 단어를 받음
        total_vad_duration = sum(seg['end'] - seg['start'] for seg in vad_segments)

        word_idx = 0
        for i, vad_seg in enumerate(vad_segments):
            # 세그먼트가 너무 짧으면 스킵
            duration = vad_seg['end'] - vad_seg['start']
            if duration < 0.2:  # 0.2초 이하
                self.logger.debug(f"Segment {i+1} too short ({duration:.2f}s), skipping")
                continue

            # 이 세그먼트가 받을 단어 개수 계산 (duration 비례)
            seg_ratio = duration / total_vad_duration
            num_words = max(1, int(len(words) * seg_ratio))

            # 마지막 세그먼트는 남은 모든 단어를 받음
            if i == len(vad_segments) - 1:
                num_words = len(words) - word_idx

            # 단어 할당
            if word_idx < len(words):
                segment_words = words[word_idx:word_idx + num_words]
                segment_text = ' '.join(segment_words)
                word_idx += num_words

                if segment_text.strip():
                    segments.append({
                        'start': vad_seg['start'],
                        'end': vad_seg['end'],
                        'text': segment_text
                    })
                    self.logger.debug(
                        f"Segment {i+1}: {vad_seg['start']:.2f}s - {vad_seg['end']:.2f}s: "
                        f"{segment_text[:50]}..."
                    )

        self.logger.info(
            f"Assigned transcriptions to {len(segments)}/{len(vad_segments)} VAD segments "
            f"(distributed {len(words)} words by duration)"
        )

        # 시간 범위 커버리지 확인
        if segments:
            total_duration = audio.shape[0] / sr
            covered_time = sum(seg['end'] - seg['start'] for seg in segments)
            coverage = (covered_time / total_duration) * 100
            self.logger.info(
                f"Time coverage: {covered_time:.2f}s / {total_duration:.2f}s ({coverage:.1f}%)"
            )

        return segments

    def _transcribe_audio_with_timestamps(self, audio: any, sr: int) -> List[Dict]:
        """
        Whisper로 타임스탬프가 포함된 전사 수행

        Args:
            audio: Audio waveform
            sr: Sample rate

        Returns:
            segments: [{'start': 0.0, 'end': 3.5, 'text': '안녕하세요'}, ...]
        """
        # Whisper pipeline을 사용하여 타임스탬프 추출
        # generate() 대신 pipeline을 사용하면 타임스탬프를 쉽게 얻을 수 있음
        from transformers import pipeline

        # Pipeline 생성 (이미 로드된 모델 재사용)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=self.whisper_model,
            tokenizer=self.whisper_processor.tokenizer,
            feature_extractor=self.whisper_processor.feature_extractor,
            device=self.device,
        )

        # 타임스탬프 포함 전사
        # chunk_length_s: Whisper가 한 번에 처리하는 오디오 길이 (기본 30초)
        # 긴 오디오를 위해 30초로 설정하되, stride를 사용하여 겹치게 처리
        result = pipe(
            audio,
            return_timestamps=True,
            chunk_length_s=30,  # 30초씩 처리
            stride_length_s=(4, 2),  # (왼쪽 겹침, 오른쪽 겹침) - 연속성 보장
            generate_kwargs={
                "language": "korean",
                "task": "transcribe"
            }
        )

        self.logger.info(f"Whisper raw result keys: {result.keys()}")
        if 'text' in result:
            self.logger.info(f"Full transcription: {result['text'][:200]}...")

        segments = []
        if "chunks" in result:
            # chunks: [{'timestamp': (start, end), 'text': 'text'}, ...]
            for chunk in result["chunks"]:
                if chunk["timestamp"] and chunk["timestamp"][0] is not None:
                    segments.append({
                        'start': chunk["timestamp"][0],
                        'end': chunk["timestamp"][1] if chunk["timestamp"][1] is not None else chunk["timestamp"][0] + 1.0,
                        'text': chunk["text"].strip()
                    })

        self.logger.info(f"Whisper extracted {len(segments)} segments with timestamps")
        for i, seg in enumerate(segments[:5]):  # 처음 5개만 로그
            self.logger.info(f"  Segment {i+1}: {seg['start']:.2f}s - {seg['end']:.2f}s: {seg['text']}")

        return segments

    def _run_mfa_align(self, corpus_dir: Path, output_dir: Path):
        """
        MFA Python API를 사용하여 정렬 수행 (subprocess 대신 직접 호출)

        Args:
            corpus_dir: audio.wav와 audio.txt를 포함하는 디렉토리
            output_dir: TextGrid 출력을 저장할 디렉토리
        """
        self.logger.info(f"MFA 정렬 실행 중: {corpus_dir} -> {output_dir}")

        try:
            # MFA Python API를 직접 import (새 프로세스 생성하지 않음)
            from montreal_forced_aligner.alignment.pretrained import PretrainedAligner

            # PretrainedAligner 인스턴스 생성
            aligner = PretrainedAligner(
                corpus_directory=str(corpus_dir),
                dictionary_path=self.dictionary_path,
                acoustic_model_path=self.acoustic_model_path,
                output_directory=str(output_dir)
            )

            # 세부 옵션은 속성이 있을 때만 설정 (버전별 API 차이 대응)
            if hasattr(aligner, "output_format"):
                aligner.output_format = "long_textgrid"
            if hasattr(aligner, "num_jobs"):
                # CPU 코어 수에 맞게 병렬 처리 (2025-10-28 성능 최적화)
                import os
                aligner.num_jobs = min(os.cpu_count() or 1, 8)
            if hasattr(aligner, "clean"):
                aligner.clean = True
            if hasattr(aligner, "overwrite"):
                aligner.overwrite = True

            # 정렬 수행 (align 메서드 사용)
            aligner.align()

            # TextGrid 파일 export (MFA는 내부 캐시에 저장하므로 명시적 export 필요)
            if hasattr(aligner, 'export_files'):
                self.logger.info(f"Exporting TextGrid files to {output_dir}")
                aligner.export_files(str(output_dir), output_format="long_textgrid")

            self.logger.info(f"MFA 정렬 완료")

        except Exception as e:
            self.logger.error(f"MFA 정렬 실패: {str(e)}")
            raise RuntimeError(f"MFA alignment failed: {str(e)}") from e

    def _parse_textgrid(
        self,
        textgrid_path: Path,
        transcription: str,
        duration: float
    ) -> Dict:
        """
        Parse MFA TextGrid output to extract phoneme intervals

        Args:
            textgrid_path: Path to TextGrid file
            transcription: Original transcription
            duration: Audio duration

        Returns:
            dict: Parsed phoneme data
        """
        # Load TextGrid
        tg = textgrid.openTextgrid(str(textgrid_path), includeEmptyIntervals=False)

        # MFA creates tiers: "words" and "phones"
        # We need the "phones" tier for phoneme-level alignment

        phonemes = []
        intervals = []
        words = []

        # Extract phones (phonemes)
        if 'phones' in tg.tierNames:
            phone_tier = tg.getTier('phones')
            for entry in phone_tier.entries:
                phone_label = entry.label.strip()
                start_time = entry.start
                end_time = entry.end

                # Skip silence markers
                if phone_label in ['', 'sp', 'sil', 'spn']:
                    continue

                phonemes.append(phone_label)
                intervals.append((start_time, end_time))

            # DEBUG: 추출된 IPA 음소 로그 출력
            self.logger.info(f"DEBUG: MFA가 추출한 IPA 음소 ({len(phonemes)}개): {phonemes[:30]}")  # 처음 30개만

            # Convert IPA to Jamo
            jamo_list, unmapped = convert_ipa_list_to_jamo(phonemes)

            # Log conversion statistics
            stats = get_jamo_statistics(phonemes)
            self.logger.info(f"IPA→Jamo 변환 통계:")
            self.logger.info(f"  총 음소: {stats['total_phonemes']}")
            self.logger.info(f"  변환 성공: {stats['mapped_phonemes']}")
            self.logger.info(f"  변환 실패: {stats['unmapped_phonemes']}")
            self.logger.info(f"  성공률: {stats['success_rate']:.1f}%")

            if unmapped:
                self.logger.warning(f"미매핑 IPA 기호: {list(set(unmapped))}")
        else:
            self.logger.warning("No 'phones' tier found in TextGrid")
            jamo_list = []
            unmapped = []

        # Extract words (for reference)
        if 'words' in tg.tierNames:
            word_tier = tg.getTier('words')
            seen_words = set()
            duplicate_words = 0

            for entry in word_tier.entries:
                word_label = entry.label.strip()
                start_time = entry.start
                end_time = entry.end

                if word_label:
                    # 부동소수점 오차 방지: 저장 시부터 반올림된 값 사용
                    rounded_start = round(start_time, 3)
                    rounded_end = round(end_time, 3)
                    word_key = (word_label, rounded_start, rounded_end)

                    # DEBUG: 코드 실행 확인용
                    if "학문이나" in word_label:
                        self.logger.info(f"DEBUG [_parse_textgrid]: 학문이나 발견 - 원본({start_time:.6f}, {end_time:.6f}) -> 반올림({rounded_start:.3f}, {rounded_end:.3f})")

                    if word_key in seen_words:
                        duplicate_words += 1
                        self.logger.warning(
                            f"MFA TextGrid에 중복 단어 발견: {word_label} "
                            f"({rounded_start:.3f}s, {rounded_end:.3f}s)"
                        )
                    else:
                        seen_words.add(word_key)
                        words.append((word_label, rounded_start, rounded_end))

            if duplicate_words > 0:
                self.logger.warning(f"총 {duplicate_words}개의 중복 단어를 MFA TextGrid에서 발견하여 제거함")

        return {
            'transcription': transcription,
            'phonemes_ipa': phonemes,  # Original IPA phonemes
            'phonemes_jamo': jamo_list if phonemes else [],  # Converted Jamo phonemes
            'phonemes': phonemes,  # Keep backward compatibility
            'intervals': intervals,
            'words': words,
            'duration': duration,
            'conversion_stats': get_jamo_statistics(phonemes) if phonemes else None
        }

    def _resolve_model_resource(
        self,
        identifier: Union[str, Path],
        resource_type: str
    ) -> str:
        """
        Resolve an MFA model/dictionary identifier to an on-disk path.

        Args:
            identifier: Path or registered MFA model name.
            resource_type: Either 'acoustic' or 'dictionary'.

        Returns:
            Absolute path to the resource (or the original identifier if resolution fails).
        """
        path = Path(identifier)
        if path.exists():
            return str(path)

        try:
            from montreal_forced_aligner.models import ModelManager

            manager = ModelManager()
            if resource_type == "acoustic":
                model = manager.get_acoustic_model(identifier)
            else:
                model = manager.get_dictionary_model(identifier)

            resolved_path = getattr(model, "path", None)
            if resolved_path:
                self.logger.info(
                    f"Resolved MFA {resource_type} model '{identifier}' -> {resolved_path}"
                )
                return resolved_path
        except Exception as exc:
            self.logger.warning(
                f"Could not auto-resolve MFA {resource_type} '{identifier}': {exc}. "
                "Proceeding with provided identifier."
            )

        return str(identifier)

    def _validate_resource_path(self, path_str: str, resource_label: str) -> None:
        """Ensure the resolved MFA resource path exists before alignment."""
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(
                f"MFA {resource_label} not found: {path}. "
                "Download it with `mfa model download` or provide an absolute path."
            )

    def _save_combined_textgrid(
        self,
        phonemes: List[str],
        intervals: List[Tuple[float, float]],
        words: List[Tuple[str, float, float]],
        duration: float,
        output_path: Path
    ):
        """
        세그먼트별 결과를 하나의 TextGrid로 저장

        Args:
            phonemes: 모든 음소 리스트
            intervals: 음소 타임스탬프
            words: 단어 타임스탬프
            duration: 전체 오디오 길이
            output_path: 저장할 경로
        """
        self.logger.info("DEBUG: _save_combined_textgrid 호출됨 - CODE VERSION 2.0 (반올림 적용)")
        from praatio import textgrid as tg
        from praatio.utilities.constants import Interval

        # Words tier 생성
        word_entries = []
        if words:
            self.logger.info(f"DEBUG: 입력된 words 개수: {len(words)}")

            # 1. 완전히 동일한 (word, start, end) 튜플 중복 제거
            seen = set()
            unique_words = []
            duplicate_count = 0
            for word, start, end in words:
                # 부동소수점 오차 방지: 반올림된 값으로 저장
                rounded_start = round(start, 3)
                rounded_end = round(end, 3)
                key = (word, rounded_start, rounded_end)

                if key not in seen:
                    seen.add(key)
                    unique_words.append((word, rounded_start, rounded_end))
                else:
                    duplicate_count += 1
                    self.logger.warning(f"중복 단어 제거 [{duplicate_count}]: {word} ({rounded_start:.3f}s, {rounded_end:.3f}s)")

            self.logger.info(f"DEBUG: 중복 제거 후 words 개수: {len(unique_words)} (제거: {duplicate_count}개)")

            # 2. 시간순 정렬
            sorted_words = sorted(unique_words, key=lambda x: x[1])

            # 3. Interval 생성 (중복 방지)
            # 주의: start, end는 이미 Line 930에서 round(start, 3)로 반올림되어 있음
            current_time = 0
            added_intervals = set()  # (word, start, end) 추가된 구간 추적

            for word, start, end in sorted_words:
                # start, end는 이미 반올림된 값이므로 재반올림 불필요
                interval_key = (word, start, end)

                # 이미 추가된 구간이면 스킵
                if interval_key in added_intervals:
                    self.logger.warning(f"Interval 중복 스킵: {word} ({start:.3f}s, {end:.3f}s)")
                    continue

                # 단어 사이 silence 추가
                if start > current_time:
                    word_entries.append(Interval(current_time, start, ""))

                word_entries.append(Interval(start, end, word))
                added_intervals.add(interval_key)
                current_time = end

            # 마지막 silence
            if current_time < duration:
                word_entries.append(Interval(current_time, duration, ""))
        else:
            word_entries.append(Interval(0, duration, ""))

        words_tier = tg.IntervalTier('words', word_entries, minT=0, maxT=duration)

        # Phones tier 생성
        phone_entries = []
        if phonemes and intervals:
            # 1. 완전히 동일한 (phoneme, start, end) 튜플 중복 제거
            seen = set()
            unique_phones = []
            for phoneme, (start, end) in zip(phonemes, intervals):
                # 부동소수점 오차 방지: 반올림된 값으로 저장
                rounded_start = round(start, 3)
                rounded_end = round(end, 3)
                key = (phoneme, rounded_start, rounded_end)

                if key not in seen:
                    seen.add(key)
                    unique_phones.append((phoneme, rounded_start, rounded_end))
                else:
                    self.logger.warning(f"중복 음소 제거: {phoneme} ({rounded_start:.3f}s, {rounded_end:.3f}s)")

            # 2. 시간순 정렬
            sorted_phones = sorted(unique_phones, key=lambda x: x[1])

            # 3. Interval 생성 (중복 방지)
            # 주의: start, end는 이미 Line 982에서 round(start, 3)로 반올림되어 있음
            current_time = 0
            added_intervals = set()  # (phoneme, start, end) 추가된 구간 추적

            for phoneme, start, end in sorted_phones:
                # start, end는 이미 반올림된 값이므로 재반올림 불필요
                interval_key = (phoneme, start, end)

                # 이미 추가된 구간이면 스킵
                if interval_key in added_intervals:
                    self.logger.warning(f"음소 Interval 중복 스킵: {phoneme} ({start:.3f}s, {end:.3f}s)")
                    continue

                # 음소 사이 silence 추가
                if start > current_time:
                    phone_entries.append(Interval(current_time, start, "spn"))

                phone_entries.append(Interval(start, end, phoneme))
                added_intervals.add(interval_key)
                current_time = end

            # 마지막 silence
            if current_time < duration:
                phone_entries.append(Interval(current_time, duration, "spn"))
        else:
            phone_entries.append(Interval(0, duration, ""))

        phones_tier = tg.IntervalTier('phones', phone_entries, minT=0, maxT=duration)

        # TextGrid 생성 및 저장
        combined_tg = tg.Textgrid()
        combined_tg.minTimestamp = 0
        combined_tg.maxTimestamp = duration
        combined_tg.addTier(words_tier)
        combined_tg.addTier(phones_tier)

        # 저장
        combined_tg.save(str(output_path), format="long_textgrid", includeBlankSpaces=True)
        self.logger.info(f"DEBUG: 통합 TextGrid 저장됨 → {output_path}")


def main():
    """Test function"""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python mfa_wrapper.py <video_path>")
        sys.exit(1)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Run MFA alignment
    mfa = MFAWrapper()
    result = mfa.align_video(sys.argv[1])

    # Print results
    print("\n" + "="*60)
    print("MFA ALIGNMENT RESULTS")
    print("="*60)
    print(f"Transcription: {result['transcription']}")
    print(f"Duration: {result['duration']:.2f}s")
    print(f"Total phonemes: {len(result['phonemes'])}")
    print(f"\nPhoneme timeline (first 10):")
    for i, (phoneme, (start, end)) in enumerate(zip(result['phonemes'][:10], result['intervals'][:10])):
        print(f"  {i+1:2d}. {phoneme:3s}  [{start:6.3f}s - {end:6.3f}s]  (duration: {end-start:.3f}s)")

    if len(result['phonemes']) > 10:
        print(f"  ... and {len(result['phonemes']) - 10} more phonemes")

    print(f"\nWords (first 5):")
    for word, start, end in result['words'][:5]:
        print(f"  {word:10s}  [{start:6.3f}s - {end:6.3f}s]")


if __name__ == "__main__":
    main()
