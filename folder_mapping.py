"""
Folder structure mapping for intelligent document retrieval
Maps question types to specific folders in the project structure
"""

FOLDER_MAPPINGS = {
    "project_management": {
        "keywords": ["timeline", "schedule", "meeting", "minutes", "proposal", "presentation", "weekly report", "project plan", "milestones", "deadlines"],
        "paths": [
            "1. Project Management/D. Project Schedule",
            "1. Project Management/C. Meeting Minutes",
            "1. Project Management/B. Presentations",
            "1. Project Management/A. Proposal",
            "1. Project Management/E. Weekly Report"
        ],
        "description": "Project management documents including schedules, meetings, and reports"
    },
    
    "working_files": {
        "keywords": ["phase 1", "phase 2", "preparation", "planning", "methodology", "research", "implementation", "current work", "draft", "in progress"],
        "paths": [
            "2. Working Files/Phase 1 - Preparation and Planning",
            "2. Working Files/Phase 2 - Research & IP Methodology"
        ],
        "description": "Active working documents organized by project phases"
    },
    
    "final_deliverables": {
        "keywords": ["final", "deliverable", "report", "completed", "submission", "output", "result"],
        "paths": [
            "3. Final Reports"
        ],
        "description": "Final deliverables and completed reports"
    },
    
    "exchanged_documents": {
        "keywords": ["sent", "received", "client", "correspondence", "feedback", "review", "comments", "shared"],
        "paths": [
            "5. Exchanged Documents/In",
            "5. Exchanged Documents/Out",
            "5. Exchanged Documents/Out/Shared with Client"
        ],
        "description": "Documents exchanged with clients and stakeholders"
    },
    
    "templates": {
        "keywords": ["template", "form", "format", "standard", "blank", "example"],
        "paths": [
            "6. Templates"
        ],
        "description": "Standard templates and forms provided by the client"
    },
    
    "resources": {
        "keywords": ["resource", "reference", "knowledge", "background", "research material", "source"],
        "paths": [
            "4. Knowledgeable & Resources"
        ],
        "description": "Reference materials and knowledge resources"
    }
}

def get_relevant_folders(query):
    """
    Analyze a query and return the most relevant folders to search
    """
    query_lower = query.lower()
    relevant_folders = []
    
    for category, mapping in FOLDER_MAPPINGS.items():
        relevance_score = 0
        for keyword in mapping["keywords"]:
            if keyword in query_lower:
                relevance_score += 1
        
        if relevance_score > 0:
            relevant_folders.append({
                "category": category,
                "score": relevance_score,
                "paths": mapping["paths"],
                "description": mapping["description"]
            })
    
    # Sort by relevance score
    relevant_folders.sort(key=lambda x: x["score"], reverse=True)
    
    # If no specific match, return all folders
    if not relevant_folders:
        for category, mapping in FOLDER_MAPPINGS.items():
            relevant_folders.append({
                "category": category,
                "score": 0,
                "paths": mapping["paths"],
                "description": mapping["description"]
            })
    
    return relevant_folders

def get_folder_context(file_path):
    """
    Extract folder context from a file path to help AI understand document type
    """
    path_parts = file_path.split('/')
    
    # Look for key folder indicators
    context = []
    
    if "Project Management" in file_path:
        if "Schedule" in file_path:
            context.append("PROJECT_SCHEDULE")
        elif "Meeting Minutes" in file_path:
            context.append("MEETING_MINUTES")
        elif "Presentations" in file_path:
            context.append("PRESENTATION")
        elif "Proposal" in file_path:
            context.append("PROPOSAL")
        elif "Weekly Report" in file_path:
            context.append("WEEKLY_REPORT")
    
    elif "Working Files" in file_path:
        if "Phase 1" in file_path:
            context.append("PHASE1_WORKING")
        elif "Phase 2" in file_path:
            context.append("PHASE2_WORKING")
    
    elif "Final Reports" in file_path:
        context.append("FINAL_DELIVERABLE")
    
    elif "Exchanged Documents" in file_path:
        if "/In" in file_path:
            context.append("RECEIVED_DOCUMENT")
        elif "/Out" in file_path:
            context.append("SENT_DOCUMENT")
    
    elif "Templates" in file_path:
        context.append("TEMPLATE")
    
    elif "Knowledgeable & Resources" in file_path:
        context.append("REFERENCE_MATERIAL")
    
    return context