"""
Smart document prioritization system
Handles date-based ranking, folder hierarchies, and relevance scoring
"""

import re
from datetime import datetime
from typing import List, Tuple, Dict, Any

def extract_date_from_filename(filename: str) -> datetime:
    """Extract date from filename patterns like 'DDMMYYYY' or 'DDMM.YYYY'"""
    # Look for date patterns: 26082025, 26.08.2025, etc.
    date_patterns = [
        r'(\d{2})(\d{2})(\d{4})',  # DDMMYYYY like 26082025
        r'(\d{2})\.(\d{2})\.(\d{4})',  # DD.MM.YYYY like 26.08.2025
        r'(\d{2})-(\d{2})-(\d{4})',  # DD-MM-YYYY like 26-08-2025
        r'(\d{2})/(\d{2})/(\d{4})',  # DD/MM/YYYY like 26/08/2025
    ]
    
    for pattern in date_patterns:
        match = re.search(pattern, filename)
        if match:
            day, month, year = match.groups()
            try:
                return datetime(int(year), int(month), int(day))
            except ValueError:
                continue
    
    # If no date found, return a very old date
    return datetime(1900, 1, 1)

def is_in_old_folder(file_path: str) -> bool:
    """Check if file is in an 'Old' or 'old' folder"""
    path_lower = file_path.lower()
    return '/old/' in path_lower or '\\old\\' in path_lower

def matches_timeline_filename(filename: str) -> bool:
    """Check if filename indicates it's timeline-related"""
    filename_lower = filename.lower()
    timeline_indicators = [
        'schedule', 'timeline', 'project schedule', 
        'gantt', 'plan', 'planning', 'milestone'
    ]
    return any(indicator in filename_lower for indicator in timeline_indicators)

def calculate_smart_priority_score(meta: Dict[str, Any], is_timeline_query: bool = False) -> float:
    """
    Calculate a smart priority score for documents
    Higher score = higher priority
    """
    filename = meta['source']
    file_path = meta.get('path', '')
    folder_context = meta.get('folder_context', [])
    
    base_score = 0.0
    
    # 1. Folder context bonus
    if 'PROJECT_SCHEDULE' in folder_context:
        base_score += 1.0
    elif 'MEETING_MINUTES' in folder_context:
        base_score += 0.3
    elif 'PHASE1_WORKING' in folder_context or 'PHASE2_WORKING' in folder_context:
        base_score += 0.2
    
    # 2. Timeline query specific bonuses
    if is_timeline_query:
        # Filename relevance
        if matches_timeline_filename(filename):
            base_score += 0.5
        
        # PROJECT_SCHEDULE gets extra boost for timeline queries
        if 'PROJECT_SCHEDULE' in folder_context:
            base_score += 0.3
    
    # 3. Date-based scoring (newer files get higher scores)
    file_date = extract_date_from_filename(filename)
    if file_date.year > 1900:  # Valid date found
        # Calculate days since 2020-01-01, then normalize
        days_since_base = (file_date - datetime(2020, 1, 1)).days
        date_score = min(days_since_base / 2000.0, 1.0)  # Cap at 1.0
        base_score += date_score
    
    # 4. Penalties
    # Penalize files in 'Old' folders
    if is_in_old_folder(file_path):
        base_score -= 0.8
    
    # Penalize files with 'old' in filename
    if 'old' in filename.lower():
        base_score -= 0.3
    
    return base_score

def prioritize_documents_smart(hits: List[Tuple[int, float]], vs_meta: List[Dict], 
                              is_timeline_query: bool = False, 
                              max_results: int = 6) -> List[Tuple[int, float]]:
    """
    Smart prioritization of search results based on multiple factors
    """
    scored_hits = []
    
    for i, original_score in hits:
        meta = vs_meta[i]
        
        # Calculate smart priority score
        priority_score = calculate_smart_priority_score(meta, is_timeline_query)
        
        # Combine with original embedding similarity
        final_score = original_score + priority_score
        
        scored_hits.append((i, final_score, {
            'original_score': original_score,
            'priority_score': priority_score,
            'filename': meta['source'],
            'folder_context': meta.get('folder_context', []),
            'date': extract_date_from_filename(meta['source']),
            'is_old_folder': is_in_old_folder(meta.get('path', ''))
        }))
    
    # Sort by final score (highest first)
    scored_hits.sort(key=lambda x: x[1], reverse=True)
    
    # Return top results in the original format
    return [(i, final_score) for i, final_score, _ in scored_hits[:max_results]]

def get_prioritization_debug_info(hits_with_debug: List[Tuple]) -> List[Dict]:
    """Get debug information for prioritization decisions"""
    debug_info = []
    
    for i, final_score, debug_data in hits_with_debug:
        debug_info.append({
            'filename': debug_data['filename'],
            'original_score': debug_data['original_score'],
            'priority_boost': debug_data['priority_score'],
            'final_score': final_score,
            'date_extracted': debug_data['date'].strftime('%Y-%m-%d') if debug_data['date'].year > 1900 else 'No date',
            'is_old_folder': debug_data['is_old_folder'],
            'folder_context': debug_data['folder_context']
        })
    
    return debug_info