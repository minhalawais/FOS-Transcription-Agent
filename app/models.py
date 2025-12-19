"""
FOS Transcription API - Pydantic Models
Data models for API requests and responses
"""

from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum
from typing import Optional


# =============================================================================
# Enums
# =============================================================================

class ComplaintCategory(str, Enum):
    """Complaint category classification."""
    WORKPLACE_DISCIPLINE = "Workplace Discipline"
    SALARY_ISSUE = "Salary Issue"
    HARASSMENT = "Harassment"
    SAFETY = "Safety"
    BENEFITS = "Benefits"
    WORKING_HOURS = "Working Hours"
    DISCRIMINATION = "Discrimination"
    OTHER = "Other"


class UrgencyLevel(str, Enum):
    """Urgency level classification."""
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class ProcessingStatus(str, Enum):
    """Processing status of a transcription job."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# =============================================================================
# Transcript Models
# =============================================================================

class TranscriptSegment(BaseModel):
    """A single segment of transcribed speech."""
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    text: str = Field(..., description="Transcribed text")
    confidence: Optional[float] = Field(None, ge=0, le=1)


class DiarizedSegment(BaseModel):
    """Transcript segment with speaker identification."""
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    speaker: str = Field(..., description="Speaker label (AGENT/WORKER)")
    text: str = Field(..., description="Transcribed text")


# =============================================================================
# Complaint Models
# =============================================================================

class ComplaintData(BaseModel):
    """Extracted complaint information."""
    worker_name: str = Field(..., description="Full name of the worker")
    designation: str = Field(..., description="Job title/role")
    employee_code: Optional[str] = Field(None, description="Employee code if mentioned")
    company: str = Field(..., description="Company or brand name")
    office_branch: str = Field(..., description="Branch or location")
    category: ComplaintCategory = Field(..., description="Complaint category")
    complaint_summary: str = Field(..., description="Detailed complaint summary")
    concerned_department: str = Field(..., description="Department responsible")
    relevant_persons: list[str] = Field(default_factory=list, description="People mentioned")
    proposed_solution: str = Field(..., description="Worker's requested resolution")
    urgency: UrgencyLevel = Field(..., description="Urgency level")
    
    class Config:
        use_enum_values = True


class ComplaintCreate(ComplaintData):
    """Model for creating a new complaint."""
    ticket_number: str = Field(..., description="Unique ticket identifier")
    audio_filename: str = Field(..., description="Original audio filename")


class ComplaintResponse(ComplaintCreate):
    """Model for complaint API response."""
    id: int
    created_at: datetime
    updated_at: Optional[datetime] = None
    status: ProcessingStatus = ProcessingStatus.COMPLETED
    raw_transcript: Optional[str] = None
    
    class Config:
        from_attributes = True


# =============================================================================
# API Response Models
# =============================================================================

class TranscriptionResult(BaseModel):
    """Complete transcription result."""
    status: str = Field(default="success")
    ticket_number: str
    processing_time_seconds: float
    transcript: list[DiarizedSegment]
    complaint: ComplaintData
    raw_text: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    models_loaded: dict[str, bool] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Error response model."""
    status: str = "error"
    message: str
    detail: Optional[str] = None
