import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class SalesAnalyzer:
    def __init__(self):
        self.data = None
        
    def generate_sample_data(self, num_records=1000):
        """Generate sample sales data for demonstration"""
        np.random.seed(42)
        
        # Generate date range
        start_date = datetime(2023, 1, 1)
        date_range = [start_date + timedelta(days=x) for x in range(365)]
        
        # Sample data
        products = ['Laptop', 'Mouse', 'Keyboard', 'Monitor', 'Headphones', 'Webcam', 'Tablet', 'Phone']
        regions = ['North', 'South', 'East', 'West', 'Central']
        sales_reps = [f'Rep_{i}' for i in range(1, 21)]
        
        data = []
        for _ in range(num_records):
            record = {
                'date': np.random.choice(date_range),
                'product': np.random.choice(products),
                'region': np.random.choice(regions),
                'sales_rep': np.random.choice(sales_reps),
                'quantity': np.random.randint(1, 20),
                'unit_price': np.random.uniform(50, 2000),
                'customer_satisfaction': np.random.uniform(1, 5)
            }
            record['total_sales'] = record['quantity'] * record['unit_price']
            data.append(record)
        
        self.data = pd.DataFrame(data)
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.data['month'] = self.data['date'].dt.month
        self.data['quarter'] = self.data['date'].dt.quarter
        
        return self.data
    
    def basic_statistics(self):
        """Display basic statistics about the dataset"""
        print("=== DATASET OVERVIEW ===")
        print(f"Dataset shape: {self.data.shape}")
        print(f"Date range: {self.data['date'].min()} to {self.data['date'].max()}")
        print("\n=== BASIC STATISTICS ===")
        print(self.data[['quantity', 'unit_price', 'total_sales', 'customer_satisfaction']].describe())
        
    def filter_data(self):
        """Demonstrate data filtering operations"""
        print("\n=== DATA FILTERING EXAMPLES ===")
        
        # Filter high-value sales
        high_value_sales = self.data[self.data['total_sales'] > 20000]
        print(f"High-value sales (>$20,000): {len(high_value_sales)} records")
        
        # Filter by region and product
        laptop_north = self.data[(self.data['product'] == 'Laptop') & (self.data['region'] == 'North')]
        print(f"Laptop sales in North region: {len(laptop_north)} records")
        
        # Filter by date range (Q1 2023)
        q1_sales = self.data[self.data['quarter'] == 1]
        print(f"Q1 2023 sales: {len(q1_sales)} records")
        
        return high_value_sales, laptop_north, q1_sales
    
    def group_and_aggregate(self):
        """Demonstrate grouping and aggregation operations"""
        print("\n=== GROUPING AND AGGREGATION ===")
        
        # Group by region
        region_stats = self.data.groupby('region').agg({
            'total_sales': ['sum', 'mean', 'count'],
            'quantity': 'sum',
            'customer_satisfaction': 'mean'
        }).round(2)
        
        print("Sales by Region:")
        print(region_stats)
        
        # Group by product
        product_stats = self.data.groupby('product').agg({
            'total_sales': 'sum',
            'quantity': 'sum'
        }).sort_values('total_sales', ascending=False)
        
        print("\nTop Products by Sales:")
        print(product_stats.head())
        
        # Monthly trends
        monthly_trends = self.data.groupby('month').agg({
            'total_sales': 'sum',
            'quantity': 'sum'
        })
        
        print("\nMonthly Sales Trends:")
        print(monthly_trends)
        
        return region_stats, product_stats, monthly_trends
    
    def create_visualizations(self):
        """Create comprehensive data visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Sales Analytics Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Sales by Region (Bar Chart)
        region_sales = self.data.groupby('region')['total_sales'].sum().sort_values(ascending=False)
        axes[0, 0].bar(region_sales.index, region_sales.values)
        axes[0, 0].set_title('Total Sales by Region')
        axes[0, 0].set_ylabel('Sales ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Product Distribution (Pie Chart)
        product_sales = self.data.groupby('product')['total_sales'].sum()
        axes[0, 1].pie(product_sales.values, labels=product_sales.index, autopct='%1.1f%%')
        axes[0, 1].set_title('Sales Distribution by Product')
        
        # 3. Monthly Sales Trend (Line Chart)
        monthly_sales = self.data.groupby('month')['total_sales'].sum()
        axes[0, 2].plot(monthly_sales.index, monthly_sales.values, marker='o', linewidth=2)
        axes[0, 2].set_title('Monthly Sales Trend')
        axes[0, 2].set_xlabel('Month')
        axes[0, 2].set_ylabel('Sales ($)')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Sales vs Customer Satisfaction (Scatter Plot)
        axes[1, 0].scatter(self.data['customer_satisfaction'], self.data['total_sales'], alpha=0.6)
        axes[1, 0].set_title('Sales vs Customer Satisfaction')
        axes[1, 0].set_xlabel('Customer Satisfaction')
        axes[1, 0].set_ylabel('Total Sales ($)')
        
        # 5. Top Sales Representatives (Horizontal Bar)
        top_reps = self.data.groupby('sales_rep')['total_sales'].sum().sort_values(ascending=True).tail(10)
        axes[1, 1].barh(top_reps.index, top_reps.values)
        axes[1, 1].set_title('Top 10 Sales Representatives')
        axes[1, 1].set_xlabel('Total Sales ($)')
        
        # 6. Quantity Distribution (Histogram)
        axes[1, 2].hist(self.data['quantity'], bins=20, edgecolor='black', alpha=0.7)
        axes[1, 2].set_title('Quantity Distribution')
        axes[1, 2].set_xlabel('Quantity')
        axes[1, 2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('sales_analytics_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Additional correlation heatmap
        plt.figure(figsize=(10, 8))
        numeric_cols = ['quantity', 'unit_price', 'total_sales', 'customer_satisfaction']
        correlation_matrix = self.data[numeric_cols].corr()
        
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix of Numeric Variables')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def advanced_analysis(self):
        """Perform advanced analysis"""
        print("\n=== ADVANCED ANALYSIS ===")
        
        # Quartile analysis
        sales_quartiles = self.data['total_sales'].quantile([0.25, 0.5, 0.75])
        print("Sales Quartiles:")
        print(sales_quartiles)
        
        # Performance categorization
        self.data['performance_category'] = pd.cut(
            self.data['total_sales'],
            bins=[0, sales_quartiles[0.25], sales_quartiles[0.75], float('inf')],
            labels=['Low', 'Medium', 'High']
        )
        
        performance_summary = self.data.groupby('performance_category').agg({
            'total_sales': ['count', 'mean'],
            'customer_satisfaction': 'mean'
        }).round(2)
        
        print("\nPerformance Category Summary:")
        print(performance_summary)
        
        # Seasonal analysis
        seasonal_analysis = self.data.groupby('quarter').agg({
            'total_sales': 'sum',
            'customer_satisfaction': 'mean'
        }).round(2)
        
        print("\nSeasonal Analysis:")
        print(seasonal_analysis)
    
    def export_results(self):
        """Export processed data and summary statistics"""
        # Export main dataset
        self.data.to_csv('sales_data_processed.csv', index=False)
        
        # Export summary statistics
        summary_stats = {
            'region_summary': self.data.groupby('region')['total_sales'].agg(['sum', 'mean', 'count']),
            'product_summary': self.data.groupby('product')['total_sales'].agg(['sum', 'mean', 'count']),
            'monthly_summary': self.data.groupby('month')['total_sales'].agg(['sum', 'mean', 'count'])
        }
        
        with pd.ExcelWriter('sales_analysis_summary.xlsx') as writer:
            for sheet_name, data in summary_stats.items():
                data.to_excel(writer, sheet_name=sheet_name)
        
        print("\nData exported successfully:")
        print("- sales_data_processed.csv")
        print("- sales_analysis_summary.xlsx")
        print("- sales_analytics_dashboard.png")
        print("- correlation_heatmap.png")

def main():
    """Main execution function"""
    print("🚀 Welcome to Sales Data Analytics Project")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = SalesAnalyzer()
    
    # Generate and load data
    print("📊 Generating sample dataset...")
    data = analyzer.generate_sample_data(1000)
    
    # Basic statistics
    analyzer.basic_statistics()
    
    # Demonstrate filtering
    analyzer.filter_data()
    
    # Demonstrate grouping and aggregation
    analyzer.group_and_aggregate()
    
    # Create visualizations
    print("\n📈 Creating visualizations...")
    analyzer.create_visualizations()
    
    # Advanced analysis
    analyzer.advanced_analysis()
    
    # Export results
    print("\n💾 Exporting results...")
    analyzer.export_results()
    
    print("\n✅ Analysis complete! Check your GitHub repository for all files.")
    print("\nNext Steps:")
    print("1. Upload this script to your GitHub repository")
    print("2. Include the generated CSV, Excel, and PNG files")
    print("3. Add a README.md explaining your analysis")
    print("4. Share on LinkedIn with #NativeSoftTech #Internship #PythonDevelopment")

if __name__ == "__main__":
    main()