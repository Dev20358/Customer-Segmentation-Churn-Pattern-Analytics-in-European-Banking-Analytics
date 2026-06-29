"""
Customer Segmentation & Churn Pattern Analytics in European Banking
Unified Mentor Internship Project — Data Analyst Batch Jan 2026
The European Central Bank
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="European Bank Churn Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Helper — safe churn rate ─────────────────────────────────────────────────
def safe_pct(series):
    """Returns churn % or 0.0 if series is empty or all NaN."""
    if len(series) == 0:
        return 0.0
    val = series.mean()
    return round(float(val) * 100, 1) if pd.notna(val) else 0.0

def empty_fig(msg="No data for selected filters"):
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=14, color="gray"))
    fig.update_layout(height=300, template="plotly_white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig

# ─── Data Loading & Preparation ──────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("European_Bank.csv")
    df = df.drop(columns=['Surname'])

    df['Geography']       = df['Geography'].astype(str)
    df['Gender']          = df['Gender'].astype(str)
    df['CreditScore']     = df['CreditScore'].astype(int)
    df['Age']             = df['Age'].astype(int)
    df['Tenure']          = df['Tenure'].astype(int)
    df['Balance']         = df['Balance'].astype(float)
    df['NumOfProducts']   = df['NumOfProducts'].astype(int)
    df['HasCrCard']       = df['HasCrCard'].astype(int)
    df['IsActiveMember']  = df['IsActiveMember'].astype(int)
    df['EstimatedSalary'] = df['EstimatedSalary'].astype(float)
    df['Exited']          = df['Exited'].astype(int)

    # ── Customer Segmentation Design ─────────────────────────────────────────
    df['Age_Group'] = pd.cut(
        df['Age'], bins=[0, 30, 45, 60, 120],
        labels=['<30', '30–45', '46–60', '60+']
    ).astype(str)

    df['Credit_Band'] = pd.cut(
        df['CreditScore'], bins=[0, 579, 719, 850],
        labels=['Low', 'Medium', 'High']
    ).astype(str)

    df['Tenure_Group'] = pd.cut(
        df['Tenure'], bins=[-1, 2, 6, 10],
        labels=['New', 'Mid-term', 'Long-term']
    ).astype(str)

    df['Balance_Segment'] = pd.cut(
        df['Balance'], bins=[-1, 0, 75000, 300000],
        labels=['Zero-balance', 'Low-balance', 'High-balance']
    ).astype(str)

    # High-value flag — top 25% balance (computed on full dataset always)
    hv_threshold = df['Balance'].quantile(0.75)
    df['Is_HighValue'] = (df['Balance'] >= hv_threshold).astype(int)

    return df

df = load_data()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 European Bank Churn")
    st.markdown("**The European Central Bank**  \nUnified Mentor · Data Analyst Intern · Jan 2026")
    st.divider()
    st.subheader("Segment Filters")

    selected_geo     = st.multiselect("Geography",        ['France','Spain','Germany'],                         default=['France','Spain','Germany'])
    selected_gender  = st.multiselect("Gender",           ['Female','Male'],                                    default=['Female','Male'])
    selected_age     = st.multiselect("Age Group",        ['<30','30–45','46–60','60+'],                        default=['<30','30–45','46–60','60+'])
    selected_credit  = st.multiselect("Credit Score Band",['Low','Medium','High'],                              default=['Low','Medium','High'])
    selected_tenure  = st.multiselect("Tenure Group",     ['New','Mid-term','Long-term'],                       default=['New','Mid-term','Long-term'])
    selected_balance = st.multiselect("Balance Segment",  ['Zero-balance','Low-balance','High-balance'],        default=['Zero-balance','Low-balance','High-balance'])

    st.divider()
    st.caption(f"Total customers: {len(df):,} · Overall churn: {df['Exited'].mean()*100:.1f}%")

# ─── Apply Filters ────────────────────────────────────────────────────────────
dff = df.copy()
if selected_geo:     dff = dff[dff['Geography'].isin(selected_geo)]
if selected_gender:  dff = dff[dff['Gender'].isin(selected_gender)]
if selected_age:     dff = dff[dff['Age_Group'].isin(selected_age)]
if selected_credit:  dff = dff[dff['Credit_Band'].isin(selected_credit)]
if selected_tenure:  dff = dff[dff['Tenure_Group'].isin(selected_tenure)]
if selected_balance: dff = dff[dff['Balance_Segment'].isin(selected_balance)]
dff = dff.reset_index(drop=True)

# ─── Dynamic KPIs ────────────────────────────────────────────────────────────
total_customers    = len(dff)
total_churned      = int(dff['Exited'].sum()) if total_customers > 0 else 0
overall_churn_rate = safe_pct(dff['Exited'])

hv_df              = dff[dff['Is_HighValue'] == 1]
hv_churn_ratio     = safe_pct(hv_df['Exited'])

geo_churn          = dff.groupby('Geography')['Exited'].mean() if total_customers > 0 else pd.Series(dtype=float)
geo_risk           = geo_churn.idxmax() if len(geo_churn) > 0 else 'N/A'
geo_risk_val       = round(geo_churn.max() * 100, 1) if len(geo_churn) > 0 else 0

inactive           = dff[dff['IsActiveMember'] == 0]
engagement_drop    = safe_pct(inactive['Exited'])

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("# 🏦 Customer Segmentation & Churn Pattern Analytics")
st.markdown("**The European Central Bank** · European Banking Dataset · 10,000 customers")
st.divider()

# ─── KPI Cards ───────────────────────────────────────────────────────────────
st.subheader("📊 KPI Summary")

if total_customers == 0:
    st.warning("⚠️ No data matches the selected filters. Please adjust your segment filters.")
else:
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Overall Churn Rate",        f"{overall_churn_rate}%",           help="% customers who exited")
    with k2:
        st.metric("Total Churned",             f"{total_churned:,}",               help="Total customers who exited")
    with k3:
        st.metric("High-Value Churn Ratio",    f"{hv_churn_ratio}%",              help="Churn among top 25% balance customers")
    with k4:
        st.metric("Geographic Risk Index",     f"{geo_risk} ({geo_risk_val}%)",   help="Region with highest churn rate")
    with k5:
        st.metric("Engagement Drop Indicator", f"{engagement_drop}%",             help="Churn rate among inactive members")

    st.divider()

    # ─── Tabs ────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Overall Churn Summary",
        "🌍 Geography-wise Churn",
        "👥 Age & Tenure Churn",
        "💎 High-Value Customer Churn"
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — OVERALL CHURN SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        st.subheader("Overall Churn Summary")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Overall churn distribution**")
            churn_counts = dff['Exited'].value_counts().reset_index()
            churn_counts.columns = ['Status', 'Count']
            churn_counts['Status'] = churn_counts['Status'].map({1: 'Churned', 0: 'Retained'})
            fig1 = px.pie(churn_counts, names='Status', values='Count',
                          color='Status',
                          color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'})
            fig1.update_layout(height=350, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig1, width='content')

        with col2:
            st.markdown("**Segment-wise churn rates**")
            seg_data = {
                'Gender: Female':   safe_pct(dff[dff['Gender']=='Female']['Exited']),
                'Gender: Male':     safe_pct(dff[dff['Gender']=='Male']['Exited']),
                'Has Credit Card':  safe_pct(dff[dff['HasCrCard']==1]['Exited']),
                'No Credit Card':   safe_pct(dff[dff['HasCrCard']==0]['Exited']),
                'Active Member':    safe_pct(dff[dff['IsActiveMember']==1]['Exited']),
                'Inactive Member':  safe_pct(dff[dff['IsActiveMember']==0]['Exited']),
            }
            seg_df = pd.DataFrame({'Segment': list(seg_data.keys()), 'Churn Rate (%)': list(seg_data.values())})
            fig2 = go.Figure(go.Bar(x=seg_df['Churn Rate (%)'], y=seg_df['Segment'],
                                    orientation='h', marker_color='#378ADD'))
            fig2.update_layout(height=350, template='plotly_white',
                               xaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig2, width='content')

        # Churned vs retained profile
        st.markdown("**Churned vs retained — average financial profile**")
        profile = dff.groupby('Exited').agg(
            Avg_CreditScore=('CreditScore','mean'),
            Avg_Age=('Age','mean'),
            Avg_Tenure=('Tenure','mean'),
            Avg_Balance=('Balance','mean'),
            Avg_NumProducts=('NumOfProducts','mean'),
            Avg_Salary=('EstimatedSalary','mean')
        ).round(1).reset_index()
        profile['Exited'] = profile['Exited'].map({0:'Retained', 1:'Churned'})
        profile = profile.rename(columns={'Exited':'Status'})
        st.dataframe(profile, width='content', hide_index=True)

        # Credit score band churn
        st.markdown("**Churn rate by credit score band**")
        cb = dff[dff['Credit_Band'].isin(['Low','Medium','High'])]
        if len(cb) > 0:
            credit_ch = cb.groupby('Credit_Band')['Exited'].mean().reindex(['Low','Medium','High']).fillna(0).reset_index()
            credit_ch.columns = ['Credit Band','Churn Rate']
            credit_ch['Churn Rate'] = (credit_ch['Churn Rate']*100).round(1)
            fig3 = go.Figure(go.Bar(x=credit_ch['Credit Band'], y=credit_ch['Churn Rate'],
                                    marker_color=['#E24B4A','#EF9F27','#1D9E75']))
            fig3.update_layout(height=300, template='plotly_white',
                               yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig3, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

        # Balance segment churn
        st.markdown("**Churn rate by balance segment**")
        bs = dff[dff['Balance_Segment'].isin(['Zero-balance','Low-balance','High-balance'])]
        if len(bs) > 0:
            bal_ch = bs.groupby('Balance_Segment')['Exited'].mean().reindex(['Zero-balance','Low-balance','High-balance']).fillna(0).reset_index()
            bal_ch.columns = ['Balance Segment','Churn Rate']
            bal_ch['Churn Rate'] = (bal_ch['Churn Rate']*100).round(1)
            fig4 = go.Figure(go.Bar(x=bal_ch['Balance Segment'], y=bal_ch['Churn Rate'],
                                    marker_color=['#378ADD','#EF9F27','#E24B4A']))
            fig4.update_layout(height=300, template='plotly_white',
                               yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig4, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — GEOGRAPHY-WISE CHURN
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        st.subheader("Geography-wise Churn Visualization")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Churn rate by geography**")
            geo_ch = dff.groupby('Geography')['Exited'].mean().reset_index()
            geo_ch.columns = ['Geography','Churn Rate']
            geo_ch['Churn Rate'] = (geo_ch['Churn Rate']*100).round(1)
            if len(geo_ch) > 0:
                fig5 = go.Figure(go.Bar(x=geo_ch['Geography'], y=geo_ch['Churn Rate'],
                                        marker_color='#378ADD'))
                fig5.update_layout(height=350, template='plotly_white',
                                   yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig5, width='content')
            else:
                st.plotly_chart(empty_fig(), width='content')

        with col2:
            st.markdown("**Churn count by geography**")
            geo_count = dff.groupby(['Geography','Exited']).size().reset_index()
            geo_count.columns = ['Geography','Exited','Count']
            geo_count['Status'] = geo_count['Exited'].map({0:'Retained',1:'Churned'})
            if len(geo_count) > 0:
                fig6 = px.bar(geo_count, x='Geography', y='Count', color='Status',
                              barmode='group',
                              color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'})
                fig6.update_layout(height=350, template='plotly_white',
                                   yaxis_title='Number of Customers', margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig6, width='content')
            else:
                st.plotly_chart(empty_fig(), width='content')

        # Geography × Age interaction
        st.markdown("**Geography × Age group churn interaction**")
        geo_age = dff[dff['Age_Group'].isin(['<30','30–45','46–60','60+'])]
        if len(geo_age) > 0:
            geo_age_ch = geo_age.groupby(['Geography','Age_Group'])['Exited'].mean().reset_index()
            geo_age_ch.columns = ['Geography','Age Group','Churn Rate']
            geo_age_ch['Churn Rate'] = (geo_age_ch['Churn Rate']*100).round(1)
            fig7 = px.bar(geo_age_ch, x='Age Group', y='Churn Rate', color='Geography', barmode='group',
                          labels={'Churn Rate':'Churn Rate (%)'})
            fig7.update_layout(height=360, template='plotly_white',
                               yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig7, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

        # Gender by geography
        st.markdown("**Gender-based churn differences by geography**")
        geo_gen = dff.groupby(['Geography','Gender'])['Exited'].mean().reset_index()
        geo_gen.columns = ['Geography','Gender','Churn Rate']
        geo_gen['Churn Rate'] = (geo_gen['Churn Rate']*100).round(1)
        if len(geo_gen) > 0:
            fig8 = px.bar(geo_gen, x='Geography', y='Churn Rate', color='Gender', barmode='group',
                          labels={'Churn Rate':'Churn Rate (%)'})
            fig8.update_layout(height=340, template='plotly_white',
                               yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig8, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

        # Financial stability vs churn
        st.markdown("**Average balance — churned vs retained by geography**")
        geo_bal = dff.groupby(['Geography','Exited'])['Balance'].mean().reset_index()
        geo_bal.columns = ['Geography','Exited','Avg Balance']
        geo_bal['Status'] = geo_bal['Exited'].map({0:'Retained',1:'Churned'})
        geo_bal['Avg Balance'] = geo_bal['Avg Balance'].round(0)
        if len(geo_bal) > 0:
            fig9 = px.bar(geo_bal, x='Geography', y='Avg Balance', color='Status', barmode='group',
                          color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'})
            fig9.update_layout(height=340, template='plotly_white',
                               yaxis_title='Average Balance (€)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig9, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — AGE & TENURE CHURN
    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        st.subheader("Age & Tenure Churn Comparison")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Churn rate by age group**")
            age_f = dff[dff['Age_Group'].isin(['<30','30–45','46–60','60+'])]
            if len(age_f) > 0:
                age_ch = age_f.groupby('Age_Group')['Exited'].mean().reindex(['<30','30–45','46–60','60+']).fillna(0).reset_index()
                age_ch.columns = ['Age Group','Churn Rate']
                age_ch['Churn Rate'] = (age_ch['Churn Rate']*100).round(1)
                fig10 = go.Figure(go.Bar(x=age_ch['Age Group'], y=age_ch['Churn Rate'],
                                         marker_color='#8B5CF6'))
                fig10.update_layout(height=320, template='plotly_white',
                                    yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig10, width='content')
            else:
                st.plotly_chart(empty_fig(), width='content')

        with col2:
            st.markdown("**Churn rate by tenure group**")
            ten_f = dff[dff['Tenure_Group'].isin(['New','Mid-term','Long-term'])]
            if len(ten_f) > 0:
                ten_ch = ten_f.groupby('Tenure_Group')['Exited'].mean().reindex(['New','Mid-term','Long-term']).fillna(0).reset_index()
                ten_ch.columns = ['Tenure Group','Churn Rate']
                ten_ch['Churn Rate'] = (ten_ch['Churn Rate']*100).round(1)
                fig11 = go.Figure(go.Bar(x=ten_ch['Tenure Group'], y=ten_ch['Churn Rate'],
                                          marker_color='#1DB954'))
                fig11.update_layout(height=320, template='plotly_white',
                                    yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig11, width='content')
            else:
                st.plotly_chart(empty_fig(), width='content')

        # Age count
        st.markdown("**Churn count by age group**")
        age_cnt = dff[dff['Age_Group'].isin(['<30','30–45','46–60','60+'])]
        if len(age_cnt) > 0:
            age_count = age_cnt.groupby(['Age_Group','Exited']).size().reset_index()
            age_count.columns = ['Age Group','Exited','Count']
            age_count['Status'] = age_count['Exited'].map({0:'Retained',1:'Churned'})
            fig12 = px.bar(age_count, x='Age Group', y='Count', color='Status', barmode='group',
                           color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'})
            fig12.update_layout(height=340, template='plotly_white',
                                yaxis_title='Number of Customers', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig12, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

        # Tenure count
        st.markdown("**Churn count by tenure group**")
        ten_cnt = dff[dff['Tenure_Group'].isin(['New','Mid-term','Long-term'])]
        if len(ten_cnt) > 0:
            ten_count = ten_cnt.groupby(['Tenure_Group','Exited']).size().reset_index()
            ten_count.columns = ['Tenure Group','Exited','Count']
            ten_count['Status'] = ten_count['Exited'].map({0:'Retained',1:'Churned'})
            fig13 = px.bar(ten_count, x='Tenure Group', y='Count', color='Status', barmode='group',
                           color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'})
            fig13.update_layout(height=340, template='plotly_white',
                                yaxis_title='Number of Customers', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig13, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

        # Engagement drop — inactivity vs churn
        st.markdown("**Engagement drop indicator — inactivity vs churn by age group**")
        eng_f = dff[dff['Age_Group'].isin(['<30','30–45','46–60','60+'])]
        if len(eng_f) > 0:
            eng = eng_f.groupby(['Age_Group','IsActiveMember'])['Exited'].mean().reset_index()
            eng.columns = ['Age Group','IsActiveMember','Churn Rate']
            eng['Churn Rate'] = (eng['Churn Rate']*100).round(1)
            eng['Engagement'] = eng['IsActiveMember'].map({1:'Active',0:'Inactive'})
            fig14 = px.bar(eng, x='Age Group', y='Churn Rate', color='Engagement', barmode='group',
                           color_discrete_map={'Active':'#1D9E75','Inactive':'#E24B4A'})
            fig14.update_layout(height=340, template='plotly_white',
                                yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig14, width='content')
        else:
            st.plotly_chart(empty_fig(), width='content')

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 — HIGH-VALUE CUSTOMER CHURN
    # ════════════════════════════════════════════════════════════════════════
    with tab4:
        st.subheader("High-Value Customer Churn Explorer")

        if len(hv_df) == 0:
            st.info("No high-value customers match the selected filters.")
        else:
            # High-balance churners pie
            st.markdown("**High-balance churners vs retained**")
            hv_counts = hv_df['Exited'].value_counts().reset_index()
            hv_counts.columns = ['Status','Count']
            hv_counts['Status'] = hv_counts['Status'].map({1:'Churned',0:'Retained'})
            fig15 = px.pie(hv_counts, names='Status', values='Count',
                           color='Status',
                           color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'})
            fig15.update_layout(height=350, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig15, width='content')

            col1, col2 = st.columns(2)
            with col1:
                # Salary vs balance churn patterns
                st.markdown("**Salary vs balance — churned vs retained (high-value)**")
                hv_scatter = hv_df.copy()
                hv_scatter['Status'] = hv_scatter['Exited'].map({0:'Retained',1:'Churned'})
                fig16 = px.scatter(
                    hv_scatter, x='Balance', y='EstimatedSalary', color='Status',
                    color_discrete_map={'Churned':'#E24B4A','Retained':'#1D9E75'},
                    opacity=0.6,
                    labels={'Balance':'Balance (€)','EstimatedSalary':'Estimated Salary (€)'}
                )
                fig16.update_layout(height=380, template='plotly_white',
                                    margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig16, width='content')

            with col2:
                # High-value churn by geography
                st.markdown("**High-value churn rate by geography**")
                hv_geo = hv_df.groupby('Geography')['Exited'].mean().reset_index()
                hv_geo.columns = ['Geography','Churn Rate']
                hv_geo['Churn Rate'] = (hv_geo['Churn Rate']*100).round(1)
                fig17 = go.Figure(go.Bar(x=hv_geo['Geography'], y=hv_geo['Churn Rate'],
                                          marker_color='#8B5CF6'))
                fig17.update_layout(height=380, template='plotly_white',
                                    yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig17, width='content')

            # Revenue risk — total balance at risk by geography
            st.markdown("**Revenue risk from churn — total balance at risk by geography**")
            rev = dff[dff['Exited']==1].groupby('Geography')['Balance'].sum().reset_index()
            rev.columns = ['Geography','Balance at Risk']
            if len(rev) > 0:
                fig18 = go.Figure(go.Bar(x=rev['Geography'], y=rev['Balance at Risk'],
                                          marker_color='#E24B4A'))
                fig18.update_layout(height=320, template='plotly_white',
                                    yaxis_title='Total Balance at Risk (€)',
                                    margin=dict(l=10,r=10,t=10,b=10))
                fig18.update_yaxes(tickformat=',.0f')
                st.plotly_chart(fig18, width='content')
            else:
                st.plotly_chart(empty_fig(), width='content')

            # High-value churn by age group
            st.markdown("**High-value customer churn rate by age group**")
            hv_age = hv_df[hv_df['Age_Group'].isin(['<30','30–45','46–60','60+'])]
            if len(hv_age) > 0:
                hv_age_ch = hv_age.groupby('Age_Group')['Exited'].mean().reindex(['<30','30–45','46–60','60+']).fillna(0).reset_index()
                hv_age_ch.columns = ['Age Group','Churn Rate']
                hv_age_ch['Churn Rate'] = (hv_age_ch['Churn Rate']*100).round(1)
                fig19 = go.Figure(go.Bar(x=hv_age_ch['Age Group'], y=hv_age_ch['Churn Rate'],
                                          marker_color='#8B5CF6'))
                fig19.update_layout(height=300, template='plotly_white',
                                    yaxis_title='Churn Rate (%)', margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig19, width='content')
            else:
                st.plotly_chart(empty_fig(), width='content')

# ─── Footer ──────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='font-size:12px;color:#999;text-align:center;'>"
    "Customer Segmentation & Churn Analytics · The European Central Bank · "
    "Unified Mentor Internship Jan 2026 Batch · Built with Streamlit & Plotly"
    "</p>",
    unsafe_allow_html=True
)