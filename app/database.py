"""
FOS Transcription API - Database Models
SQLAlchemy ORM models for persistent storage
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Enum as SQLEnum
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from datetime import datetime

Base = declarative_base()


class Complaint(Base):
    """Complaint database model."""
    
    __tablename__ = "complaints"
    
    id = Column(Integer, primary_key=True, index=True)
    ticket_number = Column(String(50), unique=True, index=True, nullable=False)
    
    # Worker Information
    worker_name = Column(String(255), nullable=False)
    designation = Column(String(100))
    employee_code = Column(String(50))
    company = Column(String(255), nullable=False)
    office_branch = Column(String(255))
    
    # Complaint Details
    category = Column(String(50), nullable=False)
    complaint_summary = Column(Text, nullable=False)
    concerned_department = Column(String(100))
    relevant_persons = Column(Text)  # JSON array stored as text
    proposed_solution = Column(Text)
    urgency = Column(String(20), default="Medium")
    
    # Processing Information
    audio_filename = Column(String(255))
    raw_transcript = Column(Text)
    processing_time_seconds = Column(Float)
    status = Column(String(20), default="completed")
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<Complaint {self.ticket_number}: {self.worker_name}>"
