"""
FOS Transcription - Pipeline Orchestrator
Production-grade end-to-end transcription pipeline
"""

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

from loguru import logger

from .audio_processor import AudioProcessor, AudioMetadata
from .transcriber import Transcriber, TranscriptSegment
from .diarizer import Diarizer, DiarizedSegment, SpeakerSegment
from .extractor import Extractor, ExtractedComplaint


@dataclass
class PipelineResult:
    """Complete result from transcription pipeline."""
    status: str
    ticket_number: str
    processing_time_seconds: float
    audio_metadata: AudioMetadata
    transcript_segments: List[DiarizedSegment]
    complaint: ExtractedComplaint
    raw_text: str
    warnings: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "status": self.status,
            "ticket_number": self.ticket_number,
            "processing_time_seconds": round(self.processing_time_seconds, 2),
            "audio_metadata": {
                "duration_seconds": round(self.audio_metadata.duration_seconds, 2),
                "format": self.audio_metadata.format
            },
            "transcript": [seg.to_dict() for seg in self.transcript_segments],
            "complaint": self.complaint.model_dump(),
            "raw_text": self.raw_text,
            "warnings": self.warnings
        }


class TranscriptionPipeline:
    """
    Production-grade end-to-end transcription pipeline.
    
    Orchestrates all processing stages:
    1. Audio preprocessing (noise reduction)
    2. Speech-to-text transcription
    3. Speaker diarization
    4. LLM complaint extraction
    
    Features:
    - Lazy model loading
    - Proper resource cleanup
    - Comprehensive logging
    - Error handling with fallbacks
    """
    
    def __init__(
        self,
        hf_token: str,
        whisper_model: str = "large-v3",
        ollama_model: str = "qwen2.5:14b",
        device: str = "cuda",
        compute_type: str = "float16",
        ollama_host: str = "http://localhost:11434"
    ):
        """
        Initialize the pipeline.
        
        Args:
            hf_token: HuggingFace token for PyAnnote
            whisper_model: Whisper model size
            ollama_model: Ollama model for extraction
            device: Compute device (cuda/cpu)
            compute_type: Whisper compute type
            ollama_host: Ollama API host
        """
        self.hf_token = hf_token
        self.whisper_model = whisper_model
        self.ollama_model = ollama_model
        self.device = device
        self.compute_type = compute_type
        self.ollama_host = ollama_host
        
        # Lazy-loaded components
        self._audio_processor: Optional[AudioProcessor] = None
        self._transcriber: Optional[Transcriber] = None
        self._diarizer: Optional[Diarizer] = None
        self._extractor: Optional[Extractor] = None
        
        logger.info("TranscriptionPipeline initialized (lazy loading enabled)")
    
    @property
    def audio_processor(self) -> AudioProcessor:
        """Get or create audio processor."""
        if self._audio_processor is None:
            logger.info("Loading AudioProcessor...")
            self._audio_processor = AudioProcessor(
                noise_reduction_strength=0.75,
                enable_voice_enhancement=True
            )
        return self._audio_processor
    
    @property
    def transcriber(self) -> Transcriber:
        """Get or create transcriber."""
        if self._transcriber is None:
            logger.info("Loading Transcriber...")
            self._transcriber = Transcriber(
                model_size=self.whisper_model,
                device=self.device,
                compute_type=self.compute_type
            )
        return self._transcriber
    
    @property
    def diarizer(self) -> Diarizer:
        """Get or create diarizer."""
        if self._diarizer is None:
            logger.info("Loading Diarizer...")
            self._diarizer = Diarizer(
                hf_token=self.hf_token,
                device=self.device
            )
        return self._diarizer
    
    @property
    def extractor(self) -> Extractor:
        """Get or create extractor."""
        if self._extractor is None:
            logger.info("Loading Extractor...")
            self._extractor = Extractor(
                model=self.ollama_model,
                host=self.ollama_host
            )
        return self._extractor
    
    def process(
        self,
        audio_path: str,
        ticket_number: Optional[str] = None,
        language: str = "ur"
    ) -> PipelineResult:
        """
        Process audio file through the complete pipeline.
        
        Args:
            audio_path: Path to audio file
            ticket_number: Optional ticket number (generated if not provided)
            language: Transcription language (default: Urdu)
            
        Returns:
            PipelineResult with all extracted data
        """
        start_time = time.time()
        warnings: List[str] = []
        
        # Generate ticket number if not provided
        if not ticket_number:
            # Try to extract from filename
            filename = Path(audio_path).stem
            if filename and len(filename) > 5:
                ticket_number = filename
            else:
                ticket_number = f"TK{datetime.now().strftime('%y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        
        logger.info(f"=== Starting pipeline for: {ticket_number} ===")
        
        processed_path = None
        
        try:
            # =====================================================
            # Stage 1: Audio Preprocessing
            # =====================================================
            logger.info("[Stage 1/4] Audio preprocessing...")
            
            audio_samples, processed_path, audio_metadata = self.audio_processor.process(
                audio_path
            )
            
            logger.info(
                f"Audio processed: {audio_metadata.duration_seconds:.1f}s, "
                f"format: {audio_metadata.format}"
            )
            
            # =====================================================
            # Stage 2: Transcription
            # =====================================================
            logger.info("[Stage 2/4] Transcription (Whisper)...")
            
            transcript_segments = self.transcriber.transcribe(
                audio_samples,
                language=language,
                enable_vad=True
            )
            
            if not transcript_segments:
                warnings.append("No speech detected in audio")
                logger.warning("No transcript segments returned")
            else:
                logger.info(f"Transcribed: {len(transcript_segments)} segments")
            
            # =====================================================
            # Stage 3: Speaker Diarization
            # =====================================================
            logger.info("[Stage 3/4] Speaker diarization (PyAnnote)...")
            
            try:
                speaker_segments, speaker_durations = self.diarizer.diarize(
                    processed_path
                )
                
                speaker_labels = self.diarizer.label_speakers(
                    speaker_segments,
                    speaker_durations
                )
                
                diarized_segments = self.diarizer.merge_with_transcript(
                    transcript_segments,
                    speaker_segments,
                    speaker_labels
                )
                
                logger.info(
                    f"Diarization complete: {len(speaker_durations)} speakers detected"
                )
                
            except Exception as e:
                logger.warning(f"Diarization failed, using fallback: {e}")
                warnings.append(f"Diarization failed: {str(e)}")
                
                # Fallback: all segments as WORKER
                diarized_segments = [
                    DiarizedSegment(
                        start=seg.start,
                        end=seg.end,
                        speaker="WORKER",
                        text=seg.text,
                        confidence=seg.confidence
                    )
                    for seg in transcript_segments
                ]
            
            # =====================================================
            # Stage 4: LLM Extraction
            # =====================================================
            logger.info("[Stage 4/4] Complaint extraction (LLM)...")
            
            formatted_transcript = self.diarizer.format_diarized_transcript(
                diarized_segments
            )
            
            complaint = self.extractor.extract_with_fallback(
                formatted_transcript,
                diarized_segments
            )
            
            # Validate extraction
            validation_issues = self.extractor.validate_extraction(complaint)
            if validation_issues:
                warnings.extend(validation_issues)
                logger.warning(f"Extraction validation issues: {validation_issues}")
            
            logger.info(f"Extraction complete: {complaint.worker_name}")
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Build result
            result = PipelineResult(
                status="success",
                ticket_number=ticket_number,
                processing_time_seconds=processing_time,
                audio_metadata=audio_metadata,
                transcript_segments=diarized_segments,
                complaint=complaint,
                raw_text=formatted_transcript,
                warnings=warnings
            )
            
            logger.info(
                f"=== Pipeline complete: {ticket_number} "
                f"({processing_time:.1f}s) ==="
            )
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Pipeline failed after {processing_time:.1f}s: {e}")
            raise
            
        finally:
            # Cleanup temporary files
            if processed_path:
                try:
                    temp_path = Path(processed_path)
                    if temp_path.exists() and 'tmp' in str(temp_path).lower():
                        temp_path.unlink()
                        logger.debug(f"Cleaned up temp file: {processed_path}")
                except Exception as e:
                    logger.warning(f"Failed to cleanup temp file: {e}")
    
    def process_batch(
        self,
        audio_paths: List[str],
        language: str = "ur"
    ) -> List[PipelineResult]:
        """
        Process multiple audio files.
        
        Args:
            audio_paths: List of paths to audio files
            language: Transcription language
            
        Returns:
            List of PipelineResult objects
        """
        results = []
        
        for i, path in enumerate(audio_paths, 1):
            logger.info(f"Processing file {i}/{len(audio_paths)}: {path}")
            
            try:
                result = self.process(path, language=language)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {path}: {e}")
                # Continue with other files
        
        return results
    
    def preload_models(self) -> Dict[str, bool]:
        """
        Preload all models for faster first inference.
        
        Returns:
            Dict of model: success status
        """
        status = {}
        
        try:
            _ = self.audio_processor
            status["audio_processor"] = True
        except Exception as e:
            logger.error(f"Failed to load audio_processor: {e}")
            status["audio_processor"] = False
        
        try:
            _ = self.transcriber
            status["transcriber"] = True
        except Exception as e:
            logger.error(f"Failed to load transcriber: {e}")
            status["transcriber"] = False
        
        try:
            _ = self.diarizer
            status["diarizer"] = True
        except Exception as e:
            logger.error(f"Failed to load diarizer: {e}")
            status["diarizer"] = False
        
        try:
            _ = self.extractor
            status["extractor"] = True
        except Exception as e:
            logger.error(f"Failed to load extractor: {e}")
            status["extractor"] = False
        
        return status
