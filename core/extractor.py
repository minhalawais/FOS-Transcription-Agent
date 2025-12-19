"""
FOS Transcription - LLM Complaint Extractor
Production-grade structured data extraction using Ollama
"""

import json
import re
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from enum import Enum

import ollama
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger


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


class ExtractedComplaint(BaseModel):
    """Validated complaint data structure."""
    worker_name: str = Field(..., description="Full name of the worker")
    designation: str = Field(default="N/A", description="Job title/role")
    employee_code: Optional[str] = Field(None, description="Employee code if mentioned")
    company: str = Field(..., description="Company or brand name")
    office_branch: str = Field(default="N/A", description="Branch or location")
    category: str = Field(..., description="Complaint category")
    complaint_summary: str = Field(..., description="Detailed complaint summary")
    concerned_department: str = Field(default="Management", description="Department responsible")
    relevant_persons: List[str] = Field(default_factory=list, description="People mentioned")
    proposed_solution: str = Field(default="N/A", description="Worker's requested resolution")
    urgency: str = Field(default="Medium", description="Urgency level")
    
    class Config:
        use_enum_values = True


class Extractor:
    """
    Production-grade LLM-based complaint data extractor.
    
    Features:
    - Structured JSON output with validation
    - Bilingual support (Urdu/English)
    - Retry logic for reliability
    - Fallback handling for extraction failures
    """
    
    SYSTEM_PROMPT = """You are an expert complaint analyst for FOS (Fruit of Sustainability) Worker Hotline.
Your job is to extract structured complaint data from call transcripts.

IMPORTANT RULES:
1. Extract information ONLY from what is explicitly stated in the transcript
2. If information is not mentioned, use "N/A" 
3. The complaint_summary should be detailed (2-3 paragraphs) and in ENGLISH
4. Translate Urdu content to English in your summary
5. Identify all people mentioned by name in relevant_persons
6. Classify urgency based on severity (harassment/safety = High, scheduling/benefits = Medium, general = Low)

CATEGORIES (choose one):
- Workplace Discipline
- Salary Issue
- Harassment
- Safety
- Benefits
- Working Hours
- Discrimination
- Other

Always respond with valid JSON only, no explanations."""

    EXTRACTION_PROMPT = """Analyze this call transcript between AGENT (FOS Hotline operator) and WORKER (caller with complaint):

--- TRANSCRIPT START ---
{transcript}
--- TRANSCRIPT END ---

Extract the following information as JSON:
{{
    "worker_name": "Full name of the worker (from the call)",
    "designation": "Job title/role mentioned",
    "employee_code": "Employee code if mentioned, otherwise null",
    "company": "Company/brand name where worker is employed",
    "office_branch": "Branch/office/location mentioned",
    "category": "One of: Workplace Discipline, Salary Issue, Harassment, Safety, Benefits, Working Hours, Discrimination, Other",
    "complaint_summary": "Detailed 2-3 paragraph summary of the complaint in English. Include the main issue, context, and any specific incidents mentioned.",
    "concerned_department": "Department that should handle this (HR, Management, Operations, etc.)",
    "relevant_persons": ["List of supervisors/managers/people mentioned by name"],
    "proposed_solution": "What the worker wants as resolution",
    "urgency": "High, Medium, or Low based on severity"
}}

Respond with ONLY the JSON object, no other text:"""

    def __init__(
        self,
        model: str = "qwen2.5:14b",
        host: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_retries: int = 3
    ):
        """
        Initialize the extractor.
        
        Args:
            model: Ollama model name
            host: Ollama API host
            temperature: LLM temperature (lower = more deterministic)
            max_retries: Number of retry attempts
        """
        self.model = model
        self.host = host
        self.temperature = temperature
        self.max_retries = max_retries
        
        # Configure ollama client
        self.client = ollama.Client(host=host)
        
        logger.info(f"Extractor initialized with model: {model}")
        
        # Verify model is available
        self._verify_model()
    
    def _verify_model(self) -> None:
        """Verify the model is available in Ollama."""
        try:
            models = self.client.list()
            available = [m['name'] for m in models.get('models', [])]
            
            # Check if model is available (handle tags)
            model_base = self.model.split(':')[0]
            if not any(model_base in m for m in available):
                logger.warning(
                    f"Model {self.model} not found. "
                    f"Available: {available}. "
                    f"Run: ollama pull {self.model}"
                )
        except Exception as e:
            logger.warning(f"Could not verify Ollama model: {e}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def extract(
        self,
        transcript: str,
        diarized_segments: Optional[List] = None
    ) -> ExtractedComplaint:
        """
        Extract structured complaint data from transcript.
        
        Args:
            transcript: Plain text transcript or formatted diarized transcript
            diarized_segments: Optional list of DiarizedSegment objects
            
        Returns:
            ExtractedComplaint object with validated data
        """
        # Format transcript if segments provided
        if diarized_segments:
            transcript = self._format_transcript(diarized_segments)
        
        logger.info("Starting complaint extraction...")
        logger.debug(f"Transcript length: {len(transcript)} chars")
        
        # Make LLM call
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": self.EXTRACTION_PROMPT.format(
                        transcript=transcript
                    )}
                ],
                format="json",
                options={
                    "temperature": self.temperature,
                    "num_predict": 2000
                }
            )
            
            content = response['message']['content']
            logger.debug(f"LLM response: {content[:500]}...")
            
            # Parse and validate JSON
            data = self._parse_json(content)
            
            # Validate with Pydantic
            complaint = ExtractedComplaint(**data)
            
            logger.info(f"Extraction successful: {complaint.worker_name}")
            
            return complaint
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            raise
    
    def _format_transcript(self, segments: List) -> str:
        """Format diarized segments into readable transcript."""
        lines = []
        current_speaker = None
        current_parts = []
        
        for seg in segments:
            speaker = getattr(seg, 'speaker', 'UNKNOWN')
            text = getattr(seg, 'text', str(seg))
            
            if speaker != current_speaker:
                if current_speaker and current_parts:
                    lines.append(f"[{current_speaker}]: {' '.join(current_parts)}")
                current_speaker = speaker
                current_parts = [text]
            else:
                current_parts.append(text)
        
        # Last speaker
        if current_speaker and current_parts:
            lines.append(f"[{current_speaker}]: {' '.join(current_parts)}")
        
        return "\n\n".join(lines)
    
    def _parse_json(self, content: str) -> Dict[str, Any]:
        """Parse JSON from LLM response, handling common issues."""
        # Try direct parse first
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code blocks
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', content)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Try to find JSON object in text
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        raise ValueError(f"Could not parse JSON from LLM response: {content[:200]}...")
    
    def extract_with_fallback(
        self,
        transcript: str,
        diarized_segments: Optional[List] = None
    ) -> ExtractedComplaint:
        """
        Extract with fallback to basic parsing on failure.
        
        Returns a partially filled complaint if LLM fails.
        """
        try:
            return self.extract(transcript, diarized_segments)
        except Exception as e:
            logger.warning(f"LLM extraction failed, using fallback: {e}")
            
            # Create minimal complaint from transcript
            return ExtractedComplaint(
                worker_name="Unknown Worker",
                designation="N/A",
                company="Unknown Company",
                category="Other",
                complaint_summary=transcript[:2000] if len(transcript) > 2000 else transcript,
                concerned_department="Management",
                proposed_solution="Please review the transcript manually",
                urgency="Medium"
            )
    
    def validate_extraction(self, complaint: ExtractedComplaint) -> List[str]:
        """
        Validate extracted data and return list of issues.
        
        Returns:
            List of validation issues (empty if all good)
        """
        issues = []
        
        if complaint.worker_name in ["N/A", "Unknown", "Unknown Worker"]:
            issues.append("Worker name not extracted")
        
        if complaint.company in ["N/A", "Unknown", "Unknown Company"]:
            issues.append("Company name not extracted")
        
        if len(complaint.complaint_summary) < 50:
            issues.append("Complaint summary too short")
        
        if not complaint.relevant_persons:
            issues.append("No relevant persons identified")
        
        return issues
