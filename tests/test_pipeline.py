"""
FOS Transcription - Test Script
Test the pipeline with sample recordings
"""

import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.pipeline import TranscriptionPipeline
from app.config import get_settings


def test_with_samples():
    """Test pipeline with sample recordings."""
    
    settings = get_settings()
    
    # Sample recordings directory
    recordings_dir = Path("Recordings")
    
    if not recordings_dir.exists():
        print(f"Error: Recordings directory not found at {recordings_dir}")
        return
    
    # Find audio files
    audio_files = (
        list(recordings_dir.glob("*.wav")) +
        list(recordings_dir.glob("*.aac")) +
        list(recordings_dir.glob("*.mp3"))
    )
    
    if not audio_files:
        print("No audio files found in Recordings directory")
        return
    
    print(f"Found {len(audio_files)} audio files")
    print("-" * 50)
    
    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = TranscriptionPipeline(
        hf_token=settings.hf_token,
        whisper_model=settings.whisper_model,
        ollama_model=settings.ollama_model,
        device=settings.device,
        compute_type=settings.compute_type,
        ollama_host=settings.ollama_host
    )
    
    # Process each file
    for audio_file in audio_files:
        print(f"\n{'='*60}")
        print(f"Processing: {audio_file.name}")
        print('='*60)
        
        try:
            result = pipeline.process(str(audio_file))
            
            print(f"\n✓ Processing complete in {result.processing_time_seconds:.1f}s")
            print(f"\nExtracted Information:")
            print(f"  - Worker: {result.complaint.worker_name}")
            print(f"  - Company: {result.complaint.company}")
            print(f"  - Designation: {result.complaint.designation}")
            print(f"  - Category: {result.complaint.category}")
            print(f"  - Urgency: {result.complaint.urgency}")
            print(f"\nComplaint Summary:")
            print(result.complaint.complaint_summary)
            
            if result.warnings:
                print(f"\n⚠ Warnings: {result.warnings}")
            
            # Compare with ground truth if available
            txt_file = audio_file.with_suffix('.txt')
            if txt_file.exists():
                print(f"\n📄 Ground truth file exists: {txt_file.name}")
                
        except Exception as e:
            print(f"\n✗ Error processing {audio_file.name}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    test_with_samples()
