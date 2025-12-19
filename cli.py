"""
FOS Transcription - CLI Tool
Command-line interface for processing audio files
"""

import argparse
import json
import sys
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.config import get_settings
from core.pipeline import TranscriptionPipeline


console = Console()


def process_single_file(
    audio_path: str,
    output_dir: str,
    settings
) -> dict:
    """Process a single audio file."""
    
    # Initialize pipeline
    pipeline = TranscriptionPipeline(
        hf_token=settings.hf_token,
        whisper_model=settings.whisper_model,
        ollama_model=settings.ollama_model,
        device=settings.device,
        compute_type=settings.compute_type,
        ollama_host=settings.ollama_host
    )
    
    # Process
    result = pipeline.process(audio_path)
    
    # Save output
    output_path = Path(output_dir) / f"{result.ticket_number}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
    
    return result.to_dict()


def display_result(result: dict):
    """Display result in a formatted table."""
    console.print()
    console.print("[bold green]✓ Transcription Complete[/bold green]")
    console.print()
    
    table = Table(title=f"Complaint: {result['ticket_number']}")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")
    
    complaint = result["complaint"]
    
    table.add_row("Worker Name", complaint["worker_name"])
    table.add_row("Company", complaint["company"])
    table.add_row("Designation", complaint["designation"])
    table.add_row("Category", complaint["category"])
    table.add_row("Urgency", complaint["urgency"])
    table.add_row("Processing Time", f"{result['processing_time_seconds']}s")
    
    console.print(table)
    
    console.print()
    console.print("[bold]Complaint Summary:[/bold]")
    console.print(complaint["complaint_summary"])


def main():
    parser = argparse.ArgumentParser(
        description="FOS Transcription CLI - Process call recordings"
    )
    
    parser.add_argument(
        "audio_path",
        help="Path to audio file or directory"
    )
    
    parser.add_argument(
        "-o", "--output",
        default="./outputs",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "-l", "--language",
        default="ur",
        help="Language code (ur=Urdu, en=English)"
    )
    
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Compute device (auto-detect if not specified)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Load settings
    settings = get_settings()
    
    if args.device:
        settings.device = args.device
    
    # Check if path exists
    path = Path(args.audio_path)
    if not path.exists():
        console.print(f"[red]Error: Path not found: {args.audio_path}[/red]")
        sys.exit(1)
    
    # Process file(s)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        if path.is_file():
            task = progress.add_task(f"Processing {path.name}...", total=None)
            
            try:
                result = process_single_file(
                    str(path),
                    args.output,
                    settings
                )
                progress.remove_task(task)
                display_result(result)
                
            except Exception as e:
                progress.remove_task(task)
                console.print(f"[red]Error: {e}[/red]")
                sys.exit(1)
        else:
            # Process directory
            audio_files = list(path.glob("**/*.wav")) + \
                         list(path.glob("**/*.mp3")) + \
                         list(path.glob("**/*.aac")) + \
                         list(path.glob("**/*.m4a"))
            
            if not audio_files:
                console.print("[yellow]No audio files found in directory[/yellow]")
                sys.exit(0)
            
            console.print(f"Found {len(audio_files)} audio files")
            
            for audio_file in audio_files:
                task = progress.add_task(f"Processing {audio_file.name}...", total=None)
                
                try:
                    result = process_single_file(
                        str(audio_file),
                        args.output,
                        settings
                    )
                    progress.remove_task(task)
                    console.print(f"[green]✓[/green] {audio_file.name} -> {result['ticket_number']}")
                    
                except Exception as e:
                    progress.remove_task(task)
                    console.print(f"[red]✗[/red] {audio_file.name}: {e}")


if __name__ == "__main__":
    main()
