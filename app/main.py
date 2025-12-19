"""
FOS Transcription - FastAPI Main Application
Production-grade REST API for transcription service
"""

import os
import shutil
import json
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from loguru import logger

from app.config import get_settings
from app.models import (
    TranscriptionResult, 
    HealthResponse, 
    ErrorResponse,
    ComplaintResponse,
    ProcessingStatus
)
from app.database import Base, Complaint
from core.pipeline import TranscriptionPipeline


# =============================================================================
# Configuration
# =============================================================================

settings = get_settings()

# Configure logging
logger.add(
    "logs/fos_transcription_{time}.log",
    rotation="1 day",
    retention="7 days",
    level="DEBUG" if settings.debug else "INFO"
)


# =============================================================================
# Application Lifespan
# =============================================================================

pipeline: Optional[TranscriptionPipeline] = None
engine = None
SessionLocal = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    global pipeline, engine, SessionLocal
    
    logger.info("Starting FOS Transcription API...")
    
    # Ensure directories exist
    settings.ensure_directories()
    Path("logs").mkdir(exist_ok=True)
    
    # Initialize database
    logger.info("Initializing database...")
    engine = create_engine(
        settings.database_url.replace("+aiosqlite", ""),
        echo=settings.debug
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    
    # Initialize pipeline (lazy loading)
    logger.info("Initializing transcription pipeline...")
    pipeline = TranscriptionPipeline(
        hf_token=settings.hf_token,
        whisper_model=settings.whisper_model,
        ollama_model=settings.ollama_model,
        device=settings.device,
        compute_type=settings.compute_type,
        ollama_host=settings.ollama_host
    )
    
    logger.info("FOS Transcription API ready!")
    
    yield
    
    # Shutdown
    logger.info("Shutting down FOS Transcription API...")


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="FOS Transcription API",
    description="AI-powered call transcription and complaint extraction for FOS Worker Hotline",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Exception Handlers
# =============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            message="Internal server error",
            detail=str(exc) if settings.debug else None
        ).model_dump()
    )


# =============================================================================
# Routes
# =============================================================================

@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded={
            "pipeline_initialized": pipeline is not None,
            "database_initialized": SessionLocal is not None
        }
    )


@app.get("/api/health/models", tags=["Health"])
async def model_status():
    """Check and preload all models (slow, use for debugging)."""
    if not pipeline:
        return {"status": "error", "message": "Pipeline not initialized"}
    
    models_loaded = pipeline.preload_models()
    return {"status": "healthy", "models": models_loaded}


@app.post("/api/transcribe", tags=["Transcription"])
async def transcribe_audio(
    file: UploadFile = File(..., description="Audio file (WAV, MP3, AAC, M4A)"),
    ticket_number: Optional[str] = Query(None, description="Optional ticket number"),
    language: str = Query("ur", description="Language code (ur=Urdu, en=English)")
):
    """
    Upload and transcribe an audio file.
    
    Returns structured complaint data extracted from the call.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    # Validate file type
    allowed_types = [".wav", ".mp3", ".aac", ".m4a", ".ogg", ".flac"]
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {allowed_types}"
        )
    
    # Save uploaded file
    upload_path = settings.upload_dir / file.filename
    
    try:
        logger.info(f"Received file: {file.filename} ({file.size} bytes)")
        
        with open(upload_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Process through pipeline
        result = pipeline.process(
            str(upload_path),
            ticket_number=ticket_number or Path(file.filename).stem,
            language=language
        )
        
        # Save to database
        save_complaint_to_db(result)
        
        # Save JSON output
        output_path = settings.output_dir / f"{result.ticket_number}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved result to: {output_path}")
        
        return result.to_dict()
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Cleanup uploaded file
        if upload_path.exists():
            upload_path.unlink()


@app.get("/api/complaints", response_model=List[ComplaintResponse], tags=["Complaints"])
async def list_complaints(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    status: Optional[str] = Query(None)
):
    """List all processed complaints."""
    if not SessionLocal:
        raise HTTPException(status_code=503, detail="Database not initialized")
    
    with SessionLocal() as session:
        query = select(Complaint).offset(skip).limit(limit)
        
        if status:
            query = query.where(Complaint.status == status)
        
        query = query.order_by(Complaint.created_at.desc())
        
        results = session.execute(query).scalars().all()
        
        return [
            ComplaintResponse(
                id=c.id,
                ticket_number=c.ticket_number,
                worker_name=c.worker_name,
                designation=c.designation or "N/A",
                employee_code=c.employee_code,
                company=c.company,
                office_branch=c.office_branch or "N/A",
                category=c.category,
                complaint_summary=c.complaint_summary,
                concerned_department=c.concerned_department or "Management",
                relevant_persons=json.loads(c.relevant_persons) if c.relevant_persons else [],
                proposed_solution=c.proposed_solution or "N/A",
                urgency=c.urgency or "Medium",
                audio_filename=c.audio_filename or "",
                created_at=c.created_at,
                updated_at=c.updated_at,
                status=ProcessingStatus(c.status) if c.status else ProcessingStatus.COMPLETED,
                raw_transcript=c.raw_transcript
            )
            for c in results
        ]


@app.get("/api/complaints/{ticket_number}", response_model=ComplaintResponse, tags=["Complaints"])
async def get_complaint(ticket_number: str):
    """Get a specific complaint by ticket number."""
    if not SessionLocal:
        raise HTTPException(status_code=503, detail="Database not initialized")
    
    with SessionLocal() as session:
        complaint = session.execute(
            select(Complaint).where(Complaint.ticket_number == ticket_number)
        ).scalar_one_or_none()
        
        if not complaint:
            raise HTTPException(status_code=404, detail="Complaint not found")
        
        return ComplaintResponse(
            id=complaint.id,
            ticket_number=complaint.ticket_number,
            worker_name=complaint.worker_name,
            designation=complaint.designation or "N/A",
            employee_code=complaint.employee_code,
            company=complaint.company,
            office_branch=complaint.office_branch or "N/A",
            category=complaint.category,
            complaint_summary=complaint.complaint_summary,
            concerned_department=complaint.concerned_department or "Management",
            relevant_persons=json.loads(complaint.relevant_persons) if complaint.relevant_persons else [],
            proposed_solution=complaint.proposed_solution or "N/A",
            urgency=complaint.urgency or "Medium",
            audio_filename=complaint.audio_filename or "",
            created_at=complaint.created_at,
            updated_at=complaint.updated_at,
            status=ProcessingStatus(complaint.status) if complaint.status else ProcessingStatus.COMPLETED,
            raw_transcript=complaint.raw_transcript
        )


def save_complaint_to_db(result) -> None:
    """Save pipeline result to database."""
    if not SessionLocal:
        logger.warning("Database not initialized, skipping save")
        return
    
    with SessionLocal() as session:
        complaint = Complaint(
            ticket_number=result.ticket_number,
            worker_name=result.complaint.worker_name,
            designation=result.complaint.designation,
            employee_code=result.complaint.employee_code,
            company=result.complaint.company,
            office_branch=result.complaint.office_branch,
            category=result.complaint.category,
            complaint_summary=result.complaint.complaint_summary,
            concerned_department=result.complaint.concerned_department,
            relevant_persons=json.dumps(result.complaint.relevant_persons),
            proposed_solution=result.complaint.proposed_solution,
            urgency=result.complaint.urgency,
            audio_filename=result.audio_metadata.original_path,
            raw_transcript=result.raw_text,
            processing_time_seconds=result.processing_time_seconds,
            status="completed"
        )
        
        session.add(complaint)
        session.commit()
        
        logger.info(f"Saved complaint to database: {result.ticket_number}")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )
