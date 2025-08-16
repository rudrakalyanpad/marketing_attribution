
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from visualizations import visualize_results, visualize_eda

# --- 1. Data Generation ---
def generate_marketing_data(num_records: int = 1000) -> pd.DataFrame:
    """
    Generates a realistic marketing dataset.

    Args:
        num_records: The number of records to generate.

    Returns:
        A pandas DataFrame with simulated marketing data.
    """
    channels = ['Email', 'Social Media', 'Paid Ads', 'Organic Search', 'Referral']
    data = {
        'date': [datetime.now() - timedelta(days=np.random.randint(0, 365)) for _ in range(num_records)],
        'customer_id': [f'cust_{i}' for i in np.random.randint(100, 500, num_records)],
        'channel': np.random.choice(channels, num_records, p=[0.2, 0.25, 0.3, 0.15, 0.1]),
        'clicks': np.random.randint(50, 500, num_records),
        'impressions': np.random.randint(1000, 10000, num_records),
        'cost': np.random.uniform(5, 100, num_records),
        'conversions': np.random.randint(0, 20, num_records),
    }
    df = pd.DataFrame(data)
    df['revenue'] = df['conversions'] * np.random.uniform(20, 150, num_records)
    
    # Introduce some missing values for demonstration
    for col in ['clicks', 'impressions', 'cost', 'conversions', 'revenue']:
        df.loc[df.sample(frac=0.05).index, col] = np.nan
        
    return df

# --- 2. Data Cleaning and Preprocessing ---
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and preprocesses the marketing data.

    Args:
        df: The raw marketing data DataFrame.

    Returns:
        A cleaned and preprocessed DataFrame.
    """
    # Handle missing values
    for col in ['clicks', 'impressions', 'cost', 'conversions', 'revenue']:
        df[col] = df[col].fillna(df[col].median())
        
    # Correct data types
    df['date'] = pd.to_datetime(df['date'])
    df['clicks'] = df['clicks'].astype(int)
    df['impressions'] = df['impressions'].astype(int)
    df['conversions'] = df['conversions'].astype(int)
    
    return df

# --- 3. Exploratory Data Analysis (EDA) ---
def perform_eda(df: pd.DataFrame):
    """
    Performs and displays exploratory data analysis.
    """
    print("--- Exploratory Data Analysis ---")
    print("\nDataset Info:")
    df.info()
    
    print("\nDescriptive Statistics:")
    print(df.describe())
    
    print("\nChannel Performance:")
    channel_performance = df.groupby('channel').agg({
        'clicks': 'sum',
        'impressions': 'sum',
        'cost': 'sum',
        'conversions': 'sum',
        'revenue': 'sum'
    }).reset_index()
    print(channel_performance)

# --- 4. Metrics Calculation ---
def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates key marketing metrics for each channel.

    Returns:
        A DataFrame with calculated metrics per channel.
    """
    channel_metrics = df.groupby('channel').agg({
        'cost': 'sum',
        'conversions': 'sum',
        'revenue': 'sum',
        'clicks':'sum'
    }).reset_index()
    
    channel_metrics['cpc'] = channel_metrics['cost'] / channel_metrics['conversions']
    channel_metrics['roi'] = (channel_metrics['revenue'] - channel_metrics['cost']) / channel_metrics['cost']
    channel_metrics['conversion_rate'] = (channel_metrics['conversions'] / channel_metrics['clicks']) * 100
    
    # Handle potential division by zero
    channel_metrics.replace([np.inf, -np.inf], 0, inplace=True)
    channel_metrics.fillna(0, inplace=True)

    # Round metrics to 2 decimal places
    for col in ['cost', 'revenue', 'cpc', 'roi', 'conversion_rate']:
        channel_metrics[col] = channel_metrics[col].round(2)
    
    return channel_metrics

# --- 5. Attribution Modeling ---
def apply_attribution_models(df: pd.DataFrame) -> dict:
    """
    Applies First Click, Last Click, and Linear attribution models.
    """
    df_sorted = df.sort_values(by=['customer_id', 'date'])
    
    # First Click Attribution
    first_click = df_sorted.drop_duplicates('customer_id', keep='first')
    first_click_attribution = first_click.groupby('channel')['conversions'].sum().reset_index()
    first_click_attribution.rename(columns={'conversions': 'first_click_conversions'}, inplace=True)

    # Last Click Attribution
    last_click = df_sorted.drop_duplicates('customer_id', keep='last')
    last_click_attribution = last_click.groupby('channel')['conversions'].sum().reset_index()
    last_click_attribution.rename(columns={'conversions': 'last_click_conversions'}, inplace=True)
    
    # Linear Attribution
    customer_journeys = df_sorted.groupby('customer_id')['channel'].apply(list).reset_index()
    converted_journeys = customer_journeys[customer_journeys['customer_id'].isin(df[df['conversions'] > 0]['customer_id'])]
    
    linear_attribution = {channel: 0.0 for channel in df['channel'].unique()}
    for journey in converted_journeys['channel']:
        for channel in set(journey):
            linear_attribution[channel] += 1 / len(set(journey))
            
    linear_attribution_df = pd.DataFrame(list(linear_attribution.items()), columns=['channel', 'linear_conversions'])

    return {
        'first_click': first_click_attribution,
        'last_click': last_click_attribution,
        'linear': linear_attribution_df
    }

# --- 6. Generate Analysis Report ---
def generate_report(metrics: pd.DataFrame, attribution: dict):
    """
    Generates a textual analysis report and saves it to a file.
    """
    print("\n--- Generating Analysis Report ---")
    best_roi_channel = metrics.loc[metrics['roi'].idxmax()]
    lowest_cpc_channel = metrics.loc[metrics['cpc'].idxmin()]

    # Create a copy for formatting the report
    report_metrics = metrics.copy()
    report_metrics['cost'] = report_metrics['cost'].apply(lambda x: f'${x:,.2f}')
    report_metrics['revenue'] = report_metrics['revenue'].apply(lambda x: f'${x:,.2f}')
    report_metrics['cpc'] = report_metrics['cpc'].apply(lambda x: f'${x:,.2f}')
    report_metrics['roi'] = report_metrics['roi'].apply(lambda x: f'{x*100:.2f}%')
    report_metrics['conversion_rate'] = report_metrics['conversion_rate'].apply(lambda x: f'{x:.2f}%')

    report = f"""
# Marketing Attribution Analysis Report

## Key Metrics

{report_metrics.to_string()}

## Attribution Analysis

{pd.merge(attribution['first_click'], attribution['last_click'], on='channel').merge(attribution['linear'], on='channel').to_string()}

## Insights and Recommendations

**Best ROI Channel**: {best_roi_channel['channel']} with an ROI of {best_roi_channel['roi']*100:.2f}%.

**Most Cost-Effective Channel**: {lowest_cpc_channel['channel']} with a CPC of ${lowest_cpc_channel['cpc']:.2f}.

**Attribution Insights**:
- **First-Click Model**: Shows which channels are effective at initiating customer journeys. Look at the channels that have high first-click conversions.
- **Last-Click Model**: Highlights channels that are strong at closing conversions. These are the channels that customers interact with just before converting.
- **Linear Model**: Gives a balanced view of all channels that contributed to conversions, treating every touchpoint equally.

**Recommendations**:
- **Invest More in {best_roi_channel['channel']}**: This channel provides the highest return and should be a priority for budget allocation. Consider scaling up campaigns on this channel.
- **Optimize {lowest_cpc_channel['channel']}**: This channel is very efficient at converting customers. Explore if there are opportunities to increase the volume of conversions from this channel without significantly increasing the cost.
- **Analyze the Full Funnel**: By comparing the three attribution models, you can understand the role of each channel in the customer journey. For example, a channel might be a good 'opener' (high first-click) but not a good 'closer' (low last-click). Use this information to tailor your marketing strategies.
"""

    with open("analysis_report.txt", "w") as f:
        f.write(report)
    print("Saved analysis report to analysis_report.txt")



# --- Main Execution ---
def main():
    """
    Main function to run the marketing attribution tracker project.
    """
    print("--- Starting Marketing Attribution Tracker ---")
    
    # 1. Generate Data
    raw_data = generate_marketing_data()
    
    # 2. Clean Data
    cleaned_data = clean_data(raw_data.copy())
    
    # 3. Perform EDA
    perform_eda(cleaned_data)
    visualize_eda(cleaned_data)
    
    # 4. Calculate Metrics
    channel_metrics = calculate_metrics(cleaned_data)
    
    # 5. Apply Attribution Models
    attribution_results = apply_attribution_models(cleaned_data)
    
    # 6. Visualize Results
    visualize_results(channel_metrics, attribution_results)
    
    # 7. Generate Report
    generate_report(channel_metrics, attribution_results)
    
    print("\n--- Project Execution Finished ---")

if __name__ == '__main__':
    main()
