"""
Streamlit App — Interactive UI for the Redrob Candidate Ranking System.
Features: Run pipeline, view results, filter candidates, download CSV, honeypot report.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import time
import logging

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OUTPUT_DIR, SUBMISSION_CSV, CANDIDATES_FILE

# Set up page config
st.set_page_config(
    page_title="Redrob Ranker | Enterprise",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Enterprise AI UI/UX
st.markdown("""
<style>
    /* Import modern minimalist typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Refined Deep Space Dark Mode Theme */
    .stApp {
        background-color: #09090b;
        color: #fafafa;
    }

    /* Minimalist Header Styling */
    h1 {
        color: #ffffff !important;
        font-weight: 700 !important;
        letter-spacing: -0.03em;
        margin-bottom: 0px !important;
        padding-bottom: 0px !important;
    }
    
    h2, h3, h4 {
        color: #f4f4f5;
        font-weight: 600;
        letter-spacing: -0.01em;
    }

    /* Elegant Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 600 !important;
        color: #ffffff !important;
        letter-spacing: -0.02em;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: #a1a1aa !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Sophisticated Card Containers */
    div[data-testid="stVerticalBlock"] > div {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 0.75rem;
        transition: border-color 0.2s ease;
    }

    div[data-testid="stVerticalBlock"] > div:hover {
        border-color: rgba(255, 255, 255, 0.15);
    }

    /* Elegant Primary Button Styling */
    button[kind="primary"] {
        background: #fafafa !important;
        border: 1px solid #fafafa !important;
        color: #09090b !important;
        font-weight: 500 !important;
        padding: 0.5rem 1.5rem !important;
        border-radius: 6px !important;
        transition: all 0.2s ease !important;
    }

    button[kind="primary"]:hover {
        background: #e4e4e7 !important;
        border-color: #e4e4e7 !important;
        transform: translateY(-1px) !important;
    }
    
    /* Secondary buttons */
    button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #fafafa !important;
        border-radius: 6px !important;
    }
    
    button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.1) !important;
        border-color: rgba(255, 255, 255, 0.2) !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #09090b;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background-color: #fafafa !important;
    }

    /* Hide default header/footer elements */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Refined Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .stTabs [data-baseweb="tab"] {
        color: #a1a1aa;
        font-weight: 500;
        padding-bottom: 0.75rem;
        padding-top: 0.75rem;
    }
    .stTabs [aria-selected="true"] {
        color: #fafafa !important;
        border-bottom-color: #fafafa !important;
        border-bottom-width: 2px !important;
    }
    
    /* Empty state styling */
    .empty-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 4rem 2rem;
        text-align: center;
        color: #a1a1aa;
        border: 1px dashed rgba(255, 255, 255, 0.15);
        border-radius: 8px;
        background: rgba(255,255,255,0.01);
    }
    
    .empty-state-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
        opacity: 0.5;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading with Cache for extreme speed
@st.cache_data
def load_submission_data(path):
    if Path(path).exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_report_data(path):
    if Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return None

def show_empty_state(icon, title, description):
    st.markdown(f"""
    <div class="empty-state">
        <div class="empty-state-icon">{icon}</div>
        <h3 style="margin-bottom: 0.5rem;">{title}</h3>
        <p style="margin: 0; color: #a1a1aa;">{description}</p>
    </div>
    """, unsafe_allow_html=True)

@st.dialog("Execution Completed Successfully 🎉")
def show_completion_popup(stats, output_path):
    st.markdown("### The Redrob Pipeline has finished processing!")
    st.markdown(f"<p style='color:#a1a1aa;'>Final artifact securely generated at: <code>{output_path.name}</code></p>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("Total Latency", f"{stats.get('total_time', 0):.2f}s")
    c2.metric("Corpus Size", f"{stats.get('total_processed', 0):,}")
    
    c3, c4 = st.columns(2)
    c3.metric("Anomalies Filtered", stats.get('honeypots_detected', 0))
    c4.metric("Final Cohort Size", 100)
    
    st.markdown("---")
    st.info("You can now close this popup and seamlessly explore the Verified Candidates and Analytics tabs.")

# Application Header
col1, col2 = st.columns([1, 10])
with col1:
    st.markdown("<div style='font-size: 2.5rem; padding-top: 5px; opacity: 0.9;'>⚡</div>", unsafe_allow_html=True)
with col2:
    st.markdown("<h1>Redrob Intelligence Layer</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#a1a1aa; font-size:0.95rem; margin-top: 2px;'>Production Candidate Ranking & Retrieval System</p>", unsafe_allow_html=True)

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### Model Configuration")
    candidates_path = st.text_input(
        "Corpus Path",
        value=str(CANDIDATES_FILE),
        help="Path to candidates.jsonl.gz"
    )
    
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    st.markdown("### Execution Plan")
    st.markdown("""
    <div style='color: #a1a1aa; font-size: 0.9em; line-height: 1.6;'>
    <b>Phase 1:</b> Heuristic Fast-Pass (100K)<br>
    <b>Phase 2:</b> Deep Semantic Embeddings<br>
    <b>Phase 3:</b> Honeypot Detection<br>
    <b>Output:</b> Top 100 Verified Roster
    </div>
    """, unsafe_allow_html=True)

# Main Content Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Execution Runtime", 
    "Verified Candidates", 
    "Integrity Report", 
    "Model Analytics"
])

with tab1:
    st.markdown("### System Execution")
    st.markdown("<p style='color:#a1a1aa; margin-bottom: 20px;'>Trigger the dual-stage ranking pipeline on the full dataset. This process utilizes multiprocessing and vector embeddings.</p>", unsafe_allow_html=True)
    
    if st.button("Initialize Pipeline", type="primary"):
        with st.spinner("Pipeline active... This may take a few minutes..."):
            progress_bar = st.progress(0, text="Initializing architecture...")
            start_time = time.time()
            
            # State for ETA calculation
            eta_state = {"start_stage1": None, "last_time": time.time(), "last_percent": 0.0, "smoothed_eta": None}
            
            def update_progress(current, total, message):
                stage1_percent = current / total
                bar_percent = min(0.1 + (stage1_percent * 0.8), 1.0)
                
                now = time.time()
                
                # Exclude model loading time by setting start time on first update
                if eta_state["start_stage1"] is None and stage1_percent > 0:
                    eta_state["start_stage1"] = now
                    eta_str = "Calculating..."
                elif eta_state["start_stage1"] is not None and stage1_percent > 0:
                    delta_percent = stage1_percent - eta_state["last_percent"]
                    delta_time = now - eta_state["last_time"]
                    
                    if delta_percent > 0 and delta_time > 0:
                        # Time remaining = remaining percent * (time per percent based on recent chunk)
                        recent_eta = (1.0 - stage1_percent) * (delta_time / delta_percent)
                        
                        # Exponential moving average to smooth out jumps
                        if eta_state["smoothed_eta"] is None:
                            eta_state["smoothed_eta"] = recent_eta
                        else:
                            eta_state["smoothed_eta"] = 0.8 * eta_state["smoothed_eta"] + 0.2 * recent_eta
                            
                        eta = eta_state["smoothed_eta"]
                        if eta > 60:
                            eta_str = f"{eta/60:.1f}m"
                        else:
                            eta_str = f"{eta:.0f}s"
                    else:
                        eta_str = "Calculating..."
                else:
                    eta_str = "Calculating..."
                    
                eta_state["last_percent"] = stage1_percent
                eta_state["last_time"] = now
                
                progress_bar.progress(bar_percent, text=f"{message} | ETA: {eta_str}")
            
            try:
                progress_bar.progress(0.05, text="Loading modules...")
                from src.pipeline import Pipeline
                
                progress_bar.progress(0.10, text="Instantiating semantic models...")
                pipeline = Pipeline()
                
                output_path = pipeline.run(
                    candidates_path=Path(candidates_path),
                    progress_callback=update_progress
                )
                
                progress_bar.progress(1.0, text="Execution Complete.")
                
                # Visual celebration and toast
                st.balloons()
                st.toast("Pipeline Execution Complete!", icon="✅")
                
                # Clear the cache so new results show instantly in other tabs
                load_submission_data.clear()
                load_report_data.clear()
                
                # Trigger the modal popup dialog
                show_completion_popup(pipeline.stats, output_path)
                    
            except Exception as e:
                st.error(f"Pipeline Error: {e}")
                st.exception(e)

with tab2:
    st.markdown("### Top Candidate Cohort")
    
    df = load_submission_data(SUBMISSION_CSV)
    
    if df is not None:
        c1, c2 = st.columns([1, 3])
        with c1:
            max_rank = st.slider("Filter by Rank Limit", 1, 100, 100)
            
        filtered_df = df[df["rank"] <= max_rank]
        
        # Display super fast using hide_index
        st.dataframe(
            filtered_df,
            hide_index=True,
            use_container_width=True, 
            height=550
        )
        
        csv_data = df.to_csv(index=False)
        st.download_button(
            "Download CSV Artifact",
            data=csv_data,
            file_name="final_submission.csv",
            mime="text/csv",
            type="secondary"
        )
    else:
        show_empty_state("📁", "No Data Available", "Run the Execution Engine to generate the candidate roster.")

with tab3:
    st.markdown("### Honeypot & Integrity Analysis")
    
    report_content = load_report_data(OUTPUT_DIR / "report.md")
    
    if report_content:
        st.markdown(f"<div style='background: rgba(255,255,255,0.02); padding: 25px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08);'>{report_content}</div>", unsafe_allow_html=True)
    else:
        show_empty_state("🛡️", "No Analysis Available", "Run the Execution Engine to generate the integrity report.")

with tab4:
    st.markdown("### Model Distribution Analytics")
    
    df = load_submission_data(SUBMISSION_CSV)
    
    if df is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Max Confidence", f"{df['score'].max():.3f}")
        c2.metric("Min Confidence", f"{df['score'].min():.3f}")
        c3.metric("Mean Score", f"{df['score'].mean():.3f}")
        c4.metric("Score Variance", f"{df['score'].std():.3f}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Elegant monochrome/blue Plotly Chart
        fig = px.bar(
            df, 
            x='rank', 
            y='score', 
            hover_data=['candidate_id', 'score'],
            labels={'rank': 'Rank Position', 'score': 'Confidence Score'},
            title="Model Confidence Decay"
        )
        
        # Update styling for Enterprise minimalist look
        fig.update_traces(marker_color='#fafafa', marker_line_color='rgba(255,255,255,0)', marker_line_width=0, opacity=0.8)
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#a1a1aa', family="Inter", size=13),
            margin=dict(l=0, r=0, t=50, b=0),
            xaxis=dict(showgrid=False, title="Rank"),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Score"),
            title_font=dict(color='#fafafa', size=16),
            hoverlabel=dict(bgcolor="#18181b", font_color="#fafafa", bordercolor="rgba(255,255,255,0.1)")
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        show_empty_state("📊", "No Metrics Available", "Run the Execution Engine to generate distribution analytics.")
