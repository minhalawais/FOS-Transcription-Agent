/**
 * FOS Transcription - Frontend Application
 * Main JavaScript for handling uploads and API communication
 */

// =============================================================================
// Configuration
// =============================================================================

const API_BASE_URL = 'http://localhost:8000/api';

// =============================================================================
// DOM Elements
// =============================================================================

const elements = {
    // Navigation
    navLinks: document.querySelectorAll('.nav-link'),
    
    // Status
    apiStatus: document.getElementById('api-status'),
    
    // Upload
    dropZone: document.getElementById('drop-zone'),
    fileInput: document.getElementById('file-input'),
    ticketNumber: document.getElementById('ticket-number'),
    language: document.getElementById('language'),
    
    // Processing
    processingContainer: document.getElementById('processing-container'),
    processingFilename: document.getElementById('processing-filename'),
    processingBadge: document.getElementById('processing-badge'),
    progressFill: document.getElementById('progress-fill'),
    processingStatus: document.getElementById('processing-status'),
    stages: [
        document.getElementById('stage-1'),
        document.getElementById('stage-2'),
        document.getElementById('stage-3'),
        document.getElementById('stage-4')
    ],
    
    // Results
    resultsContainer: document.getElementById('results-container'),
    copyJsonBtn: document.getElementById('copy-json'),
    newUploadBtn: document.getElementById('new-upload'),
    
    // Result fields
    resultTicket: document.getElementById('result-ticket'),
    resultWorkerName: document.getElementById('result-worker-name'),
    resultDesignation: document.getElementById('result-designation'),
    resultCompany: document.getElementById('result-company'),
    resultBranch: document.getElementById('result-branch'),
    resultCategory: document.getElementById('result-category'),
    resultUrgency: document.getElementById('result-urgency'),
    resultDepartment: document.getElementById('result-department'),
    resultPersons: document.getElementById('result-persons'),
    resultSummary: document.getElementById('result-summary'),
    resultSolution: document.getElementById('result-solution'),
    resultDuration: document.getElementById('result-duration'),
    transcriptViewer: document.getElementById('transcript-viewer'),
    
    // Stats
    statTime: document.getElementById('stat-time'),
    statSegments: document.getElementById('stat-segments'),
    statSpeakers: document.getElementById('stat-speakers'),
    
    // Toast
    toastContainer: document.getElementById('toast-container'),
    
    // Sections
    uploadSection: document.getElementById('upload'),
    complaintsSection: document.getElementById('complaints'),
    complaintsTbody: document.getElementById('complaints-tbody'),
    refreshComplaints: document.getElementById('refresh-complaints')
};

// Current result data (for JSON copy)
let currentResult = null;

// =============================================================================
// API Functions
// =============================================================================

async function checkApiHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        updateStatus(data.status === 'healthy');
        return data;
    } catch (error) {
        console.error('API health check failed:', error);
        updateStatus(false);
        return null;
    }
}

async function transcribeAudio(file, ticketNumber, language) {
    const formData = new FormData();
    formData.append('file', file);
    
    let url = `${API_BASE_URL}/transcribe?language=${language}`;
    if (ticketNumber) {
        url += `&ticket_number=${encodeURIComponent(ticketNumber)}`;
    }
    
    const response = await fetch(url, {
        method: 'POST',
        body: formData
    });
    
    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || 'Transcription failed');
    }
    
    return await response.json();
}

async function fetchComplaints() {
    try {
        const response = await fetch(`${API_BASE_URL}/complaints`);
        if (!response.ok) throw new Error('Failed to fetch complaints');
        return await response.json();
    } catch (error) {
        console.error('Failed to fetch complaints:', error);
        showToast('Failed to fetch complaints', 'error');
        return [];
    }
}

// =============================================================================
// UI Functions
// =============================================================================

function updateStatus(online) {
    const dot = elements.apiStatus.querySelector('.status-dot');
    const text = elements.apiStatus.querySelector('.status-text');
    
    if (online) {
        dot.classList.add('online');
        dot.classList.remove('offline');
        text.textContent = 'API Online';
    } else {
        dot.classList.add('offline');
        dot.classList.remove('online');
        text.textContent = 'API Offline';
    }
}

function showProcessing(filename) {
    elements.processingContainer.hidden = false;
    elements.resultsContainer.hidden = true;
    elements.processingFilename.textContent = filename;
    elements.progressFill.style.width = '0%';
    
    // Reset stages
    elements.stages.forEach(stage => {
        stage.classList.remove('active', 'completed');
    });
}

function updateProgress(stage, progress, status) {
    // Update stages
    elements.stages.forEach((el, i) => {
        if (i < stage - 1) {
            el.classList.remove('active');
            el.classList.add('completed');
        } else if (i === stage - 1) {
            el.classList.add('active');
            el.classList.remove('completed');
        } else {
            el.classList.remove('active', 'completed');
        }
    });
    
    // Update progress bar
    elements.progressFill.style.width = `${progress}%`;
    
    // Update status text
    elements.processingStatus.textContent = status;
}

function showResults(result) {
    currentResult = result;
    
    elements.processingContainer.hidden = true;
    elements.resultsContainer.hidden = false;
    
    const complaint = result.complaint;
    
    // Update result fields
    elements.resultTicket.textContent = result.ticket_number;
    elements.resultWorkerName.textContent = complaint.worker_name || 'N/A';
    elements.resultDesignation.textContent = complaint.designation || 'N/A';
    elements.resultCompany.textContent = complaint.company || 'N/A';
    elements.resultBranch.textContent = complaint.office_branch || 'N/A';
    elements.resultCategory.textContent = complaint.category || 'N/A';
    elements.resultDepartment.textContent = complaint.concerned_department || 'N/A';
    elements.resultPersons.textContent = 
        complaint.relevant_persons?.length > 0 
            ? complaint.relevant_persons.join(', ') 
            : 'None mentioned';
    elements.resultSummary.textContent = complaint.complaint_summary || 'N/A';
    elements.resultSolution.textContent = complaint.proposed_solution || 'N/A';
    
    // Update urgency badge
    const urgency = (complaint.urgency || 'medium').toLowerCase();
    elements.resultUrgency.textContent = complaint.urgency || 'Medium';
    elements.resultUrgency.className = `urgency-badge ${urgency}`;
    
    // Update duration
    const duration = result.audio_metadata?.duration_seconds || 0;
    elements.resultDuration.textContent = formatDuration(duration);
    
    // Update stats
    elements.statTime.textContent = `${result.processing_time_seconds}s`;
    elements.statSegments.textContent = result.transcript?.length || 0;
    
    // Count unique speakers
    const speakers = new Set(result.transcript?.map(s => s.speaker) || []);
    elements.statSpeakers.textContent = speakers.size;
    
    // Render transcript
    renderTranscript(result.transcript || []);
}

function renderTranscript(segments) {
    elements.transcriptViewer.innerHTML = '';
    
    if (segments.length === 0) {
        elements.transcriptViewer.innerHTML = '<p class="text-muted">No transcript available</p>';
        return;
    }
    
    segments.forEach(segment => {
        const speaker = (segment.speaker || 'unknown').toLowerCase();
        const div = document.createElement('div');
        div.className = `transcript-segment ${speaker}`;
        
        div.innerHTML = `
            <div class="segment-header">
                <span class="segment-speaker">${segment.speaker}</span>
                <span class="segment-time">${formatTime(segment.start)} - ${formatTime(segment.end)}</span>
            </div>
            <p class="segment-text">${escapeHtml(segment.text)}</p>
        `;
        
        elements.transcriptViewer.appendChild(div);
    });
}

function resetUI() {
    elements.processingContainer.hidden = true;
    elements.resultsContainer.hidden = true;
    elements.fileInput.value = '';
    elements.ticketNumber.value = '';
    currentResult = null;
}

function showToast(message, type = 'success') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    const icon = type === 'success' 
        ? '<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22,4 12,14.01 9,11.01"/></svg>'
        : '<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
    
    toast.innerHTML = `
        ${icon}
        <span class="toast-message">${escapeHtml(message)}</span>
    `;
    
    elements.toastContainer.appendChild(toast);
    
    setTimeout(() => {
        toast.remove();
    }, 5000);
}

function renderComplaintsTable(complaints) {
    elements.complaintsTbody.innerHTML = '';
    
    if (complaints.length === 0) {
        elements.complaintsTbody.innerHTML = `
            <tr>
                <td colspan="7" style="text-align: center; color: var(--text-tertiary);">
                    No complaints found
                </td>
            </tr>
        `;
        return;
    }
    
    complaints.forEach(complaint => {
        const row = document.createElement('tr');
        const urgencyClass = (complaint.urgency || 'medium').toLowerCase();
        
        row.innerHTML = `
            <td><code>${complaint.ticket_number}</code></td>
            <td>${escapeHtml(complaint.worker_name)}</td>
            <td>${escapeHtml(complaint.company)}</td>
            <td><span class="category-badge">${escapeHtml(complaint.category)}</span></td>
            <td><span class="urgency-badge ${urgencyClass}">${complaint.urgency}</span></td>
            <td>${formatDate(complaint.created_at)}</td>
            <td>
                <button class="btn btn-secondary" onclick="viewComplaint('${complaint.ticket_number}')">
                    View
                </button>
            </td>
        `;
        
        elements.complaintsTbody.appendChild(row);
    });
}

// =============================================================================
// Helper Functions
// =============================================================================

function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function formatDuration(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function formatDate(dateString) {
    const date = new Date(dateString);
    return date.toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric'
    });
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// =============================================================================
// Event Handlers
// =============================================================================

// Navigation
elements.navLinks.forEach(link => {
    link.addEventListener('click', (e) => {
        e.preventDefault();
        
        const target = link.getAttribute('href').substring(1);
        
        // Update active state
        elements.navLinks.forEach(l => l.classList.remove('active'));
        link.classList.add('active');
        
        // Show/hide sections
        if (target === 'upload') {
            elements.uploadSection.hidden = false;
            elements.complaintsSection.hidden = true;
        } else if (target === 'complaints') {
            elements.uploadSection.hidden = true;
            elements.complaintsSection.hidden = false;
            loadComplaints();
        }
    });
});

// Drop zone
elements.dropZone.addEventListener('click', () => {
    elements.fileInput.click();
});

elements.dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.dropZone.classList.add('dragover');
});

elements.dropZone.addEventListener('dragleave', () => {
    elements.dropZone.classList.remove('dragover');
});

elements.dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.dropZone.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileUpload(files[0]);
    }
});

elements.fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
    }
});

// Buttons
elements.copyJsonBtn?.addEventListener('click', () => {
    if (currentResult) {
        navigator.clipboard.writeText(JSON.stringify(currentResult, null, 2))
            .then(() => showToast('JSON copied to clipboard'))
            .catch(() => showToast('Failed to copy', 'error'));
    }
});

elements.newUploadBtn?.addEventListener('click', () => {
    resetUI();
});

elements.refreshComplaints?.addEventListener('click', () => {
    loadComplaints();
});

// =============================================================================
// Main Functions
// =============================================================================

async function handleFileUpload(file) {
    // Validate file type
    const validTypes = ['.wav', '.mp3', '.aac', '.m4a', '.ogg', '.flac'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    
    if (!validTypes.includes(ext)) {
        showToast(`Invalid file type: ${ext}. Supported: ${validTypes.join(', ')}`, 'error');
        return;
    }
    
    // Show processing UI
    showProcessing(file.name);
    
    // Simulate stage progression (actual processing is server-side)
    const stages = [
        { stage: 1, progress: 10, status: 'Processing audio...' },
        { stage: 1, progress: 25, status: 'Applying noise reduction...' },
        { stage: 2, progress: 40, status: 'Transcribing speech...' },
        { stage: 3, progress: 60, status: 'Detecting speakers...' },
        { stage: 4, progress: 80, status: 'Extracting complaint details...' }
    ];
    
    // Start progress animation
    let stageIndex = 0;
    const progressInterval = setInterval(() => {
        if (stageIndex < stages.length) {
            const s = stages[stageIndex];
            updateProgress(s.stage, s.progress, s.status);
            stageIndex++;
        }
    }, 2000);
    
    try {
        const ticketNumber = elements.ticketNumber.value.trim() || null;
        const language = elements.language.value;
        
        const result = await transcribeAudio(file, ticketNumber, language);
        
        clearInterval(progressInterval);
        updateProgress(4, 100, 'Complete!');
        
        // Brief delay before showing results
        setTimeout(() => {
            showResults(result);
            showToast('Transcription complete!');
        }, 500);
        
    } catch (error) {
        clearInterval(progressInterval);
        console.error('Transcription error:', error);
        showToast(error.message || 'Transcription failed', 'error');
        resetUI();
    }
}

async function loadComplaints() {
    const complaints = await fetchComplaints();
    renderComplaintsTable(complaints);
}

function viewComplaint(ticketNumber) {
    // Could open a modal or navigate to detail page
    showToast(`Viewing complaint: ${ticketNumber}`);
}

// =============================================================================
// Initialization
// =============================================================================

document.addEventListener('DOMContentLoaded', () => {
    console.log('FOS Transcription Frontend initialized');
    
    // Check API health on load
    checkApiHealth();
    
    // Check API health periodically
    setInterval(checkApiHealth, 30000);
});
