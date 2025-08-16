import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def visualize_eda(df: pd.DataFrame):
    """
    Generates and saves EDA visualizations.
    """
    print("\n--- Generating and Saving EDA Visualizations ---")
    
    # Channel performance visualization
    channel_performance = df.groupby('channel')['conversions'].sum().reset_index()
    plt.figure(figsize=(12, 6))
    sns.barplot(data=channel_performance, x='channel', y='conversions', palette='viridis', hue='channel', legend=False)
    plt.title('Total Conversions by Channel')
    plt.xlabel('Channel')
    plt.ylabel('Total Conversions')
    plt.savefig('channel_conversions.png')
    plt.close()
    print("Saved channel conversions plot to channel_conversions.png")

    # Time-series analysis visualization
    plt.figure(figsize=(14, 7))
    df.groupby(df['date'].dt.to_period('M'))['conversions'].sum().plot(kind='line')
    plt.title('Monthly Conversions Over Time')
    plt.xlabel('Month')
    plt.ylabel('Total Conversions')
    plt.savefig('monthly_conversions.png')
    plt.close()
    print("Saved monthly conversions plot to monthly_conversions.png")

def visualize_results(metrics: pd.DataFrame, attribution: dict):
    """
    Visualizes the calculated metrics and attribution results and saves them to files.
    """
    print("\n--- Generating and Saving Final Visualizations ---")
    
    # Metrics Visualization
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for ax, col, palette in zip(axes, ['cpc', 'roi', 'conversion_rate'], ['plasma', 'magma', 'cividis']):
        sns.barplot(data=metrics, x='channel', y=col, ax=ax, palette=palette, hue='channel', legend=False)
        ax.set_title(f'{col.replace("_", " ").title()} by Channel')
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f')

    plt.tight_layout()
    plt.savefig('metrics_visualization.png')
    plt.close()
    print("Saved metrics visualization to metrics_visualization.png")

    # Attribution Models Visualization
    attribution_df = pd.merge(attribution['first_click'], attribution['last_click'], on='channel')
    attribution_df = pd.merge(attribution_df, attribution['linear'], on='channel')
    
    attribution_df.set_index('channel').plot(kind='bar', figsize=(14, 7), colormap='viridis')
    plt.title('Comparison of Attribution Models')
    plt.ylabel('Number of Conversions')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('attribution_models_comparison.png')
    plt.close()
    print("Saved attribution models comparison to attribution_models_comparison.png")