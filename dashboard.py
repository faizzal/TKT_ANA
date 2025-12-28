import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
import joblib
import re
import zipfile
import os
import tempfile
import shutil

# Page Config
st.set_page_config(
    page_title="Operations Center", 
    page_icon="🏢", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Styling ---
st.markdown("""
<style>
    .metric-card {
        background-color: #0E1117;
        border: 1px solid #30333F;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #FFFFFF;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #888888;
    }
</style>
""", unsafe_allow_html=True)

# --- Constants & Mappings ---
# Approximate coordinates for Saudi Regions/Cities
LOCATION_COORDS = {
    'المركز الرئيسي': {'lat': 24.7136, 'lon': 46.6753}, # Riyadh
    'منطقة الرياض': {'lat': 24.7136, 'lon': 46.6753},
    'المنطقة الشرقية': {'lat': 26.4207, 'lon': 50.0888}, # Dammam
    'منطقة مكة المكرمة': {'lat': 21.3891, 'lon': 39.8579},
    'منطقة القصيم': {'lat': 26.3292, 'lon': 43.9750}, # Buraydah
    'منطقة عسير': {'lat': 18.2169, 'lon': 42.5053}, # Abha
    'منطقة الحدود الشمالية': {'lat': 30.9753, 'lon': 41.0381}, # Arar
    'منطقة حائل': {'lat': 27.5114, 'lon': 41.7208},
    'منطقة المدينة المنورة': {'lat': 24.5247, 'lon': 39.5692},
    'منطقة تبوك': {'lat': 28.3835, 'lon': 36.5662},
    'منطقة جازان': {'lat': 16.8894, 'lon': 42.5706},
    'منطقة الباحة': {'lat': 20.0129, 'lon': 41.4677},
    'منطقة الجوف': {'lat': 29.9697, 'lon': 40.1994}, # Sakaka
    'منطقة نجران': {'lat': 17.4924, 'lon': 44.1277},
    'عرعر': {'lat': 30.9753, 'lon': 41.0381},
    'جازان': {'lat': 16.8894, 'lon': 42.5706},
    'Unknown': {'lat': 24.7136, 'lon': 46.6753} # Default to Riyadh
}

PRIORITY_KEYWORDS = {
    'High': ['urgent', 'critical', 'immediately', 'asap', 'emergency', 'fail', 'broken', 'stopped', 'down', 'crash', 'severe'],
    'Medium': ['error', 'warning', 'slow', 'issue', 'problem', 'glitch', 'bug', 'assist'],
    'Low': ['request', 'access', 'inquiry', 'help', 'information', 'question', 'update', 'feature']
}

ARABIC_STOP_WORDS = [
    'في', 'من', 'على', 'إلى', 'عن', 'مع', 'هذا', 'هذه', 'تم', 'كان', 'كانت', 'ما', 'لا', 'لم', 'لن', 
    'أن', 'ان', 'التي', 'الذي', 'الذين', 'ذلك', 'هناك', 'كيف', 'متى', 'أين', 'هل', 'أو', 'أم', 'بين',
    'لكن', 'ولكن', 'لو', 'إذا', 'فإن', 'كما', 'كل', 'بعض', 'أي', 'شيء', 'غير', 'بعد', 'قبل', 'حتى',
    'عند', 'نحن', 'هو', 'هي', 'هم', 'أنا', 'أنت', 'بسبب', 'جدا', 'شكرا', 'تحية', 'طيبة', 'وبعد',
    'الرجاء', 'ارجو', 'يرجى', 'العمل', 'عمل', 'مساعدة', 'السلام', 'عليكم', 'ورحمة', 'الله', 'وبركاته',
    'مساء', 'صباح', 'الخير', 'السيد', 'السادة', 'تحياتي', 'يوجد', 'عدم', 'لدينا', 'عندي', 'مشكلة', 'طلب'
]

# --- Functions ---
def determine_priority(text):
    text_lower = str(text).lower()
    for priority, keywords in PRIORITY_KEYWORDS.items():
        if any(k in text_lower for k in keywords):
            return priority
    return "Low"

def map_coordinates(location):
    coords = LOCATION_COORDS.get(str(location).strip(), LOCATION_COORDS['Unknown'])
    return pd.Series([coords['lat'], coords['lon']])

def extract_topics_nmf(corpus, n_topics=5, top_words=3):
    if not corpus or len(corpus) < 5: return []
    try:
        tfidf_vectorizer = TfidfVectorizer(max_df=0.95, min_df=2, stop_words=ARABIC_STOP_WORDS, ngram_range=(1, 2))
        tfidf = tfidf_vectorizer.fit_transform(corpus)
        nmf = NMF(n_components=n_topics, random_state=42, max_iter=500).fit(tfidf)
        feature_names = tfidf_vectorizer.get_feature_names_out()
        topics = []
        for topic_idx, topic in enumerate(nmf.components_):
            top_features_ind = topic.argsort()[:-top_words - 1:-1]
            topic_label = " + ".join([feature_names[i] for i in top_features_ind])
            strength = nmf.transform(tfidf)[:, topic_idx].sum()
            topics.append({"Topic": topic_label, "Strength": strength})
        return sorted(topics, key=lambda x: x['Strength'], reverse=True)
    except: return []

def extract_archive(uploaded_file, temp_dir):
    """Extract ZIP or RAR file to temporary directory."""
    try:
        if uploaded_file.name.endswith('.zip'):
            with zipfile.ZipFile(uploaded_file, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
        elif uploaded_file.name.endswith('.rar'):
            with rarfile.RarFile(uploaded_file) as rar_ref:
                rar_ref.extractall(temp_dir)
        return True
    except Exception as e:
        st.error(f"Error extracting archive: {e}")
        return False

def find_excel_file(directory):
    """Find the first Excel file in directory (recursive)."""
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(('.xlsx', '.xls')):
                return os.path.join(root, file)
    return None

@st.cache_data
def load_data_from_file(file_path):
    """Load and process data from Excel file."""
    try:
        df = pd.read_excel(file_path)
        df['Derived_Priority'] = df['Request_description'].apply(determine_priority)
        df[['lat', 'lon']] = df['Location'].apply(map_coordinates)
        df['Hour'] = df['Request_Date'].dt.hour
        df['DayOfWeek'] = df['Request_Date'].dt.day_name()
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

# --- Main Page ---
def main():
    # File Upload Section
    st.sidebar.header("📁 Data Upload")
    uploaded_files = st.sidebar.file_uploader(
        "Upload Excel or ZIP files",
        type=['xlsx', 'xls', 'zip'],
        accept_multiple_files=True,
        help="Upload one or more Excel files (.xlsx, .xls) or ZIP archives containing Excel files"
    )
    
    df_list = []
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            # Determine file type
            if uploaded_file.name.endswith(('.xlsx', '.xls')):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                df_part = load_data_from_file(tmp_path)
                os.unlink(tmp_path)
                if not df_part.empty:
                    df_list.append(df_part)
            
            elif uploaded_file.name.endswith('.zip'):
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_archive = os.path.join(temp_dir, uploaded_file.name)
                    with open(temp_archive, 'wb') as f:
                        f.write(uploaded_file.getvalue())
                    try:
                        with zipfile.ZipFile(temp_archive, 'r') as zip_ref:
                            zip_ref.extractall(temp_dir)
                        excel_path = find_excel_file(temp_dir)
                        if excel_path:
                            df_part = load_data_from_file(excel_path)
                            if not df_part.empty:
                                df_list.append(df_part)
                        else:
                            st.error(f"No Excel file found in the ZIP archive: {uploaded_file.name}")
                    except zipfile.BadZipFile:
                        st.error(f"Invalid ZIP file: {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"Error extracting ZIP file {uploaded_file.name}: {e}")
    
    if df_list:
        df = pd.concat(df_list, ignore_index=True)
    else:
        df = pd.DataFrame()
    
    if df.empty:
        st.info("👆 Please upload your data file using the sidebar to begin analysis.")
        st.markdown("""
        ### Supported Formats:
        - **Excel Files**: `.xlsx`, `.xls`
        - **ZIP Archives**: `.zip` (containing Excel files)
        
        **Note:** RAR files are not supported. Please extract and upload as ZIP or Excel format.
        
        ### Required Columns:
        - `Request_description`
        - `Team`
        - `Location`
        - `Request_Date`
        """)
        return

    # --- Sidebar Filters ---
    st.sidebar.header("🎛️ Operational Filters")
    
    # Date Range
    min_date = df['Request_Date'].min().date()
    max_date = df['Request_Date'].max().date()
    # Default to last year
    default_start = (pd.Timestamp(max_date) - pd.Timedelta(days=365)).date()
    date_range = st.sidebar.date_input("Date Range", [default_start, max_date])
    
    # Priority
    priorities = st.sidebar.multiselect("Priority", ['High', 'Medium', 'Low'], default=['High', 'Medium', 'Low'])
    
    # Team
    teams = sorted(df['Team'].unique())
    
    # Add "ALL" option
    team_options = ["ALL"] + teams
    
    selected_teams_raw = st.sidebar.multiselect("Teams", team_options, default=["ALL"])
    
    # Process selection: if "ALL" is selected or nothing selected, use all teams; otherwise use selected teams
    if ("ALL" in selected_teams_raw) or (not selected_teams_raw):
        selected_teams = teams
    else:
        selected_teams = [t for t in selected_teams_raw if t != "ALL"]

    # Apply Filters
    mask = (
        (df['Request_Date'].dt.date >= date_range[0]) & 
        (df['Request_Date'].dt.date <= date_range[1]) &
        (df['Derived_Priority'].isin(priorities)) &
        (df['Team'].isin(selected_teams))
    )
    filtered_df = df[mask]

    # --- Dashboard Header ---
    st.title("🏢 Operational Command Center")
    st.markdown("Real-time monitoring of support ticket volume, geolocation, and recurring issues.")
    st.markdown("---")

    # --- Row 1: High-Level Metrics ---
    # Use button containers for clickability
    c1, c2, c3, c4 = st.columns(4)
    
    # Initialize session state for filters if not exists
    if 'metric_filter' not in st.session_state:
        st.session_state['metric_filter'] = None

    # Calculate metrics
    total_tickets = len(filtered_df)
    high_prio_count = len(filtered_df[filtered_df['Derived_Priority'] == 'High'])
    unique_locs = filtered_df['Location'].nunique()
    busy_hour_str = "N/A"
    if not filtered_df.empty:
         busy_hour_str = f"{filtered_df['Hour'].mode()[0]}:00"

    # --- Clickable Metric Cards Logic ---
    with c1:
        if st.button("Total Selected Tickets", key="btn_total", use_container_width=True):
             st.session_state['metric_filter'] = "Total"
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_tickets}</div></div>', unsafe_allow_html=True)

    with c2:
        if st.button("High Priority / Critical", key="btn_high", use_container_width=True):
             st.session_state['metric_filter'] = "HighPrio"
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#FF4B4B">{high_prio_count}</div></div>', unsafe_allow_html=True)
    
    with c3:
        if st.button("Active Locations", key="btn_loc", use_container_width=True):
             st.session_state['metric_filter'] = "Locations"
        st.markdown(f'<div class="metric-card"><div class="metric-value">{unique_locs}</div></div>', unsafe_allow_html=True)
    
    with c4:
        if st.button("Peak Activity Hour", key="btn_peak", use_container_width=True):
             st.session_state['metric_filter'] = "PeakHour"
        st.markdown(f'<div class="metric-card"><div class="metric-value">{busy_hour_str}</div></div>', unsafe_allow_html=True)

    # --- Apply Metric Filters to Data View ---
    final_view_df = filtered_df # Default base
    filter_msg = ""

    if st.session_state['metric_filter'] == "HighPrio":
        final_view_df = filtered_df[filtered_df['Derived_Priority'] == 'High']
        filter_msg = "Filtered by: High Priority Tickets"
    elif st.session_state['metric_filter'] == "Locations":
        # For locations, showing the list of unique locations is more useful than raw tickets? 
        # Or showing all tickets but grouped? User asked for "the data of it". 
        # Let's show the location breakdown table.
        pass # Will handle in table display
    elif st.session_state['metric_filter'] == "PeakHour":
        if not filtered_df.empty:
            peak_h = filtered_df['Hour'].mode()[0]
            final_view_df = filtered_df[filtered_df['Hour'] == peak_h]
            filter_msg = f"Filtered by: Peak Hour ({peak_h}:00)"
    elif st.session_state['metric_filter'] == "Total":
        filter_msg = "Showing All Selected Tickets"

    if filter_msg:
        st.success(filter_msg)

    st.markdown("###") # Spacer

    # --- Row 2: Geographical & Temporal ---
    col_map, col_trend = st.columns([1, 1])

    with col_map:
        st.subheader("📍 Geospatial Distribution")
        if not filtered_df.empty:
            # Aggregate by location for the map
            loc_agg = filtered_df.groupby(['Location', 'lat', 'lon']).size().reset_index(name='Count')
            
            fig_map = px.scatter_mapbox(
                loc_agg, 
                lat="lat", 
                lon="lon", 
                size="Count", 
                color="Count",
                hover_name="Location",
                zoom=4, 
                center={"lat": 24.0, "lon": 45.0},
                color_continuous_scale=px.colors.sequential.Bluered,
                mapbox_style="carto-darkmatter"
            )
            fig_map.update_layout(height=400, margin={"r":0,"t":0,"l":0,"b":0})
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("No data for map.")

    with col_trend:
        st.subheader("📈 Real-Time Volume Trend")
        if not filtered_df.empty:
            # Group by Hour for the selected range (Operational view usually focuses on hourly/daily)
            # If range is large (> 30 days), group by day. Else group by hour/date.
            if (date_range[1] - date_range[0]).days > 30:
                trend = filtered_df.groupby(filtered_df['Request_Date'].dt.date).size().reset_index(name='Count')
                x_axis = 'Request_Date'
            else:
                # Hourly aggregation across the filtered days
                trend = filtered_df.groupby(filtered_df['Request_Date'].dt.floor('h')).size().reset_index(name='Count')
                x_axis = 'Request_Date'

            fig_trend = px.area(trend, x=x_axis, y='Count', title="Ticket Volume Flow")
            fig_trend.update_layout(height=400, xaxis_title="Time", yaxis_title="Tickets")
            fig_trend.update_traces(line_color='#00CC96')
            st.plotly_chart(fig_trend, use_container_width=True)

    # --- Row 3: Heatmap & Recurring Issues ---
    c_heat, c_issues = st.columns([1, 1])

    with c_heat:
        st.subheader("🔥 Operational Heatmap (Day vs Hour)")
        if not filtered_df.empty:
            heatmap_data = filtered_df.groupby(['DayOfWeek', 'Hour']).size().reset_index(name='Count')
            # Sort days
            days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            
            fig_heat = px.density_heatmap(
                heatmap_data, 
                x='Hour', 
                y='DayOfWeek', 
                z='Count', 
                category_orders={'DayOfWeek': days_order},
                color_continuous_scale='Viridis',
                nbinsx=24
            )
            fig_heat.update_layout(height=400)
            st.plotly_chart(fig_heat, use_container_width=True)

    with c_issues:
        st.subheader("⚠️ Top Emerging Issues")
        # Just use description for the filtered view
        descriptions = filtered_df['Request_description'].dropna().astype(str).tolist()
        if len(descriptions) > 5:
            with st.spinner("Analyzing text..."):
                topics = extract_topics_nmf(descriptions, n_topics=5)
            
            if topics:
                t_df = pd.DataFrame(topics)
                fig_bar = px.bar(t_df, x='Strength', y='Topic', orientation='h', color='Strength')
                fig_bar.update_layout(yaxis={'categoryorder':'total ascending'}, height=400)
                
                # Interactivity
                selected_issue = st.plotly_chart(fig_bar, use_container_width=True, on_select="rerun", selection_mode="points")
                
                if selected_issue and len(selected_issue['selection']['points']) > 0:
                    topic_str = selected_issue['selection']['points'][0]['y']
                    st.session_state['selected_topic_drilldown'] = topic_str
            else:
                st.info("No clear topics found.")
        else:
            st.info("Not enough data for topic modeling in current filter.")

    # --- Row 4: Drill Down Data ---
    st.markdown("### 📋 Detailed Ticket Log")
    
    # Check if we have a topic filter from the chart above (overrides metric filter if newer)
    # Note: Logic priority: Topic Drilldown > Metric Filter > Base Filter
    
    display_df = final_view_df # From metric filter section above
    
    if 'selected_topic_drilldown' in st.session_state:
        topic_kws = st.session_state['selected_topic_drilldown'].split('+')
        if st.button(f"Clear Topic Filter: {st.session_state['selected_topic_drilldown']}"):
            del st.session_state['selected_topic_drilldown']
            st.rerun()
        else:
            # Apply topic filter on top of whatever else
            pattern = '|'.join([re.escape(k.strip()) for k in topic_kws])
            display_df = display_df[display_df['Request_description'].astype(str).str.contains(pattern, case=False, na=False)]

    # Special case for "Active Locations" metric click - Show aggregation instead of raw log?
    # User asked for "data of it". 
    if st.session_state.get('metric_filter') == "Locations":
        st.info("Showing Active Locations Summary")
        loc_summary = filtered_df.groupby('Location').size().reset_index(name='Ticket Volume').sort_values('Ticket Volume', ascending=False)
        st.dataframe(loc_summary, use_container_width=True)
        st.markdown("#### Detailed Tickets for these locations:")
    
    st.dataframe(
        display_df[['Request_ID', 'Request_Date', 'Team', 'Location', 'Derived_Priority', 'Request_description']], 
        use_container_width=True,
        height=300
    )

if __name__ == "__main__":
    main()

