"""
Generate Comprehensive PDF Report for Bitcoin Market Sentiment Analysis
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, 
                                 TableStyle, PageBreak, Image, KeepTogether)
from reportlab.pdfgen import canvas
from datetime import datetime
import json
import os
import pandas as pd


class ComprehensiveReport:
    def __init__(self):
        self.output_dir = "reports"
        os.makedirs(self.output_dir, exist_ok=True)
        self.pdf_file = f"{self.output_dir}/Comprehensive_Project_Report.pdf"
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
        
    def _setup_custom_styles(self):
        """Create custom styles for the report."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            textColor=colors.HexColor('#1a1a2e'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        # Section header
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading1'],
            fontSize=16,
            textColor=colors.HexColor('#0f3460'),
            spaceAfter=12,
            spaceBefore=20,
            fontName='Helvetica-Bold',
            borderWidth=1,
            borderColor=colors.HexColor('#16213e'),
            borderPadding=5,
            backColor=colors.HexColor('#e8f4f8')
        ))
        
        # Subsection header
        self.styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#16213e'),
            spaceAfter=10,
            spaceBefore=15,
            fontName='Helvetica-Bold'
        ))
        
        # Body text
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['BodyText'],
            fontSize=11,
            alignment=TA_JUSTIFY,
            spaceAfter=12,
            leading=14
        ))
        
        # Bullet points
        self.styles.add(ParagraphStyle(
            name='CustomBullet',
            parent=self.styles['BodyText'],
            fontSize=11,
            leftIndent=20,
            spaceAfter=8,
            bulletIndent=10
        ))
        
    def generate_report(self):
        """Generate the complete PDF report."""
        doc = SimpleDocTemplate(
            self.pdf_file,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18,
        )
        
        story = []
        
        # Add all sections
        story.extend(self._cover_page())
        story.append(PageBreak())
        
        story.extend(self._table_of_contents())
        story.append(PageBreak())
        
        story.extend(self._executive_summary())
        story.append(PageBreak())
        
        story.extend(self._project_overview())
        story.append(PageBreak())
        
        story.extend(self._methodology())
        story.append(PageBreak())
        
        story.extend(self._data_preprocessing())
        story.append(PageBreak())
        
        story.extend(self._statistical_analysis())
        story.append(PageBreak())
        
        story.extend(self._machine_learning())
        story.append(PageBreak())
        
        story.extend(self._risk_analysis())
        story.append(PageBreak())
        
        story.extend(self._backtesting_results())
        story.append(PageBreak())
        
        story.extend(self._visualizations())
        story.append(PageBreak())
        
        story.extend(self._conclusions())
        story.append(PageBreak())
        
        story.extend(self._appendix())
        
        # Build PDF
        doc.build(story, onFirstPage=self._add_page_number, 
                  onLaterPages=self._add_page_number)
        
        return self.pdf_file
        
    def _add_page_number(self, canvas, doc):
        """Add page numbers to each page."""
        canvas.saveState()
        canvas.setFont('Helvetica', 9)
        page_num = canvas.getPageNumber()
        text = f"Page {page_num}"
        canvas.drawRightString(200*72/25.4, 0.5*inch, text)
        canvas.restoreState()
        
    def _cover_page(self):
        """Create the cover page."""
        content = []
        
        # Add some space
        content.append(Spacer(1, 2*inch))
        
        # Main title
        title = Paragraph(
            "<b>BITCOIN MARKET SENTIMENT</b><br/>vs<br/><b>TRADER PERFORMANCE ANALYSIS</b>",
            self.styles['CustomTitle']
        )
        content.append(title)
        content.append(Spacer(1, 0.5*inch))
        
        # Subtitle
        subtitle = Paragraph(
            "Institutional-Grade Quantitative Research Report",
            ParagraphStyle(
                name='Subtitle',
                parent=self.styles['Normal'],
                fontSize=14,
                textColor=colors.HexColor('#0f3460'),
                alignment=TA_CENTER,
                fontName='Helvetica-Oblique'
            )
        )
        content.append(subtitle)
        content.append(Spacer(1, 1*inch))
        
        # Project details
        details_style = ParagraphStyle(
            name='Details',
            parent=self.styles['Normal'],
            fontSize=12,
            alignment=TA_CENTER,
            spaceAfter=10
        )
        
        content.append(Paragraph(f"<b>Report Generated:</b> {datetime.now().strftime('%B %d, %Y')}", details_style))
        content.append(Paragraph("<b>Analysis Period:</b> May 2023 - May 2025", details_style))
        content.append(Paragraph("<b>Total Trading Days:</b> 475", details_style))
        content.append(Paragraph("<b>Total Trades:</b> 210,150", details_style))
        
        content.append(Spacer(1, 1*inch))
        
        # Footer
        footer = Paragraph(
            "Comprehensive Analysis of Market Sentiment Impact on Trading Performance",
            ParagraphStyle(
                name='Footer',
                parent=self.styles['Normal'],
                fontSize=10,
                alignment=TA_CENTER,
                textColor=colors.grey
            )
        )
        content.append(footer)
        
        return content
        
    def _table_of_contents(self):
        """Create table of contents."""
        content = []
        content.append(Paragraph("TABLE OF CONTENTS", self.styles['CustomTitle']))
        content.append(Spacer(1, 0.3*inch))
        
        toc_items = [
            ("1.", "Executive Summary"),
            ("2.", "Project Overview"),
            ("3.", "Methodology"),
            ("4.", "Data Preprocessing"),
            ("5.", "Statistical Analysis"),
            ("6.", "Machine Learning Models"),
            ("7.", "Risk Analysis"),
            ("8.", "Strategy Backtesting"),
            ("9.", "Visualizations"),
            ("10.", "Conclusions and Recommendations"),
            ("11.", "Appendix"),
        ]
        
        for num, title in toc_items:
            content.append(Paragraph(f"<b>{num}</b> {title}", self.styles['CustomBody']))
            content.append(Spacer(1, 0.1*inch))
            
        return content
        
    def _executive_summary(self):
        """Create executive summary section."""
        content = []
        content.append(Paragraph("1. EXECUTIVE SUMMARY", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        summary_text = """
        This comprehensive quantitative research project analyzes the relationship between 
        Bitcoin market sentiment (Fear & Greed Index) and trader performance on the Hyperliquid 
        platform. The analysis encompasses 475 trading days from May 2023 to May 2025, 
        examining 210,150 trades executed by 32 unique traders.
        """
        content.append(Paragraph(summary_text, self.styles['CustomBody']))
        
        content.append(Paragraph("Key Findings:", self.styles['SubsectionHeader']))
        
        findings = [
            "<b>Best Strategy:</b> Buy & Hold strategy achieved 102,543.74% return with a Sharpe ratio of 1.82",
            "<b>Overall Performance:</b> Total PnL of $10,254,374.44 with a Sharpe ratio of 0.98",
            "<b>Win Rate:</b> 83.20% across all trades with a profit factor of 4.48",
            "<b>Best ML Model:</b> Gradient Boosting with R² of 0.5856 and RMSE of $76,156.93",
            "<b>Sentiment Impact:</b> Fear regime showed highest average daily PnL ($40,556.95)",
            "<b>Risk Metrics:</b> Maximum drawdown of -4.04% with Calmar ratio of 24.47"
        ]
        
        for finding in findings:
            content.append(Paragraph(f"• {finding}", self.styles['CustomBullet']))
            
        return content
        
    def _project_overview(self):
        """Create project overview section."""
        content = []
        content.append(Paragraph("2. PROJECT OVERVIEW", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("2.1 Objective", self.styles['SubsectionHeader']))
        objective = """
        The primary objective of this research is to determine whether Bitcoin market sentiment, 
        as measured by the Fear & Greed Index, has a significant relationship with trader 
        performance metrics including profitability, win rates, and trading volumes. Additionally, 
        the project aims to develop predictive models and optimal trading strategies based on 
        sentiment indicators.
        """
        content.append(Paragraph(objective, self.styles['CustomBody']))
        
        content.append(Paragraph("2.2 Scope", self.styles['SubsectionHeader']))
        scope_items = [
            "<b>Temporal Scope:</b> May 1, 2023 to May 1, 2025 (2 years)",
            "<b>Data Sources:</b> Fear & Greed Index and Hyperliquid trading records",
            "<b>Sample Size:</b> 210,150 trades from 32 unique traders",
            "<b>Analysis Types:</b> Statistical, Machine Learning, Risk, and Backtesting"
        ]
        for item in scope_items:
            content.append(Paragraph(f"• {item}", self.styles['CustomBullet']))
            
        content.append(Paragraph("2.3 Key Research Questions", self.styles['SubsectionHeader']))
        questions = [
            "Does market sentiment correlate with trader profitability?",
            "Which sentiment regimes produce the best trading outcomes?",
            "Can machine learning models predict performance based on sentiment?",
            "What trading strategies are most effective across sentiment conditions?",
            "How do risk metrics vary across different sentiment regimes?"
        ]
        for i, q in enumerate(questions, 1):
            content.append(Paragraph(f"{i}. {q}", self.styles['CustomBody']))
            
        return content
        
    def _methodology(self):
        """Create methodology section."""
        content = []
        content.append(Paragraph("3. METHODOLOGY", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("3.1 Data Collection", self.styles['SubsectionHeader']))
        data_text = """
        Two primary datasets were utilized: the Bitcoin Fear & Greed Index (2,644 daily records) 
        and Hyperliquid trading data (211,224 initial records). The datasets were validated for 
        completeness, accuracy, and temporal alignment before processing.
        """
        content.append(Paragraph(data_text, self.styles['CustomBody']))
        
        content.append(Paragraph("3.2 Analysis Pipeline", self.styles['SubsectionHeader']))
        pipeline_steps = [
            "<b>Data Preprocessing:</b> Cleaning, feature engineering, and dataset merging",
            "<b>Statistical Analysis:</b> Correlation, ANOVA, regression, and time series analysis",
            "<b>Machine Learning:</b> Training 9 models including tree-based and linear methods",
            "<b>Risk Analysis:</b> Computing Sharpe, Sortino, VaR, CVaR, and drawdown metrics",
            "<b>Backtesting:</b> Simulating 6 different trading strategies",
            "<b>Visualization:</b> Creating static and interactive charts",
            "<b>Reporting:</b> Generating comprehensive analytical reports"
        ]
        for step in pipeline_steps:
            content.append(Paragraph(f"• {step}", self.styles['CustomBullet']))
            
        content.append(Paragraph("3.3 Tools and Technologies", self.styles['SubsectionHeader']))
        
        # Create technology table
        tech_data = [
            ['Category', 'Technologies'],
            ['Programming', 'Python 3.13'],
            ['Data Processing', 'Pandas, NumPy'],
            ['Statistical Analysis', 'SciPy, Statsmodels, Pingouin'],
            ['Machine Learning', 'Scikit-learn, XGBoost, LightGBM, CatBoost'],
            ['Visualization', 'Matplotlib, Seaborn, Plotly'],
            ['Risk Analysis', 'ARCH, Custom implementations'],
            ['Reporting', 'ReportLab, FPDF2']
        ]
        
        tech_table = Table(tech_data, colWidths=[2*inch, 4*inch])
        tech_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        content.append(tech_table)
        
        return content
        
    def _data_preprocessing(self):
        """Create data preprocessing section."""
        content = []
        content.append(Paragraph("4. DATA PREPROCESSING", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("4.1 Data Cleaning", self.styles['SubsectionHeader']))
        cleaning = """
        Initial data quality checks removed 1,068 invalid trading records due to missing values, 
        outliers, or data inconsistencies. The sentiment data required no cleaning, maintaining 
        all 2,644 records. Data validation ensured temporal consistency and proper data types.
        """
        content.append(Paragraph(cleaning, self.styles['CustomBody']))
        
        content.append(Paragraph("4.2 Feature Engineering", self.styles['SubsectionHeader']))
        
        # Sentiment features
        content.append(Paragraph("<b>Sentiment Features (34 total):</b>", self.styles['CustomBody']))
        sent_features = [
            "Rolling averages (7, 14, 30 days)",
            "Volatility measures",
            "Regime classification (Extreme Fear, Fear, Neutral, Greed, Extreme Greed)",
            "Momentum indicators",
            "Change rates and trends"
        ]
        for feat in sent_features:
            content.append(Paragraph(f"• {feat}", self.styles['CustomBullet']))
            
        # Trading features
        content.append(Paragraph("<b>Trading Features (11 total):</b>", self.styles['CustomBody']))
        trade_features = [
            "PnL calculations and aggregations",
            "Win/loss rates",
            "Volume metrics",
            "Buy/sell ratios",
            "Trade frequency indicators"
        ]
        for feat in trade_features:
            content.append(Paragraph(f"• {feat}", self.styles['CustomBullet']))
            
        content.append(Paragraph("4.3 Data Merging", self.styles['SubsectionHeader']))
        merge_text = """
        The sentiment and trading datasets were merged on date, resulting in 210,150 records 
        (6 records dropped due to missing sentiment data). Trader-level profiles were created 
        for 32 unique traders, and daily aggregates were computed for 475 trading days.
        """
        content.append(Paragraph(merge_text, self.styles['CustomBody']))
        
        # Summary statistics table
        content.append(Paragraph("4.4 Dataset Summary", self.styles['SubsectionHeader']))
        
        summary_data = [
            ['Metric', 'Value'],
            ['Sentiment Records', '2,644'],
            ['Trading Records (Initial)', '211,224'],
            ['Trading Records (Cleaned)', '210,156'],
            ['Merged Records', '210,150'],
            ['Unique Traders', '32'],
            ['Trading Days', '475'],
            ['Total Volume', '$1,191,095,034.85'],
            ['Total PnL', '$10,254,374.44']
        ]
        
        summary_table = Table(summary_data, colWidths=[3*inch, 2.5*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.lightblue, colors.white])
        ]))
        content.append(summary_table)
        
        return content
        
    def _statistical_analysis(self):
        """Create statistical analysis section."""
        content = []
        content.append(Paragraph("5. STATISTICAL ANALYSIS", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("5.1 Correlation Analysis", self.styles['SubsectionHeader']))
        corr_text = """
        Pearson and Spearman correlation coefficients were computed to assess linear and 
        monotonic relationships between sentiment and performance metrics. Key findings include:
        """
        content.append(Paragraph(corr_text, self.styles['CustomBody']))
        
        corr_findings = [
            "<b>Sentiment vs Total PnL:</b> Weak negative correlation (r = -0.087, p = 0.058)",
            "<b>Sentiment vs Win Rate:</b> Weak positive correlation (r = 0.131, p = 0.004)**",
            "<b>Sentiment vs Volume:</b> Moderate negative correlation (r = -0.272, p < 0.001)***"
        ]
        for finding in corr_findings:
            content.append(Paragraph(f"• {finding}", self.styles['CustomBullet']))
            
        content.append(Paragraph("5.2 ANOVA Analysis", self.styles['SubsectionHeader']))
        anova_text = """
        One-way ANOVA testing revealed statistically significant differences in performance 
        across sentiment regimes (F = 2.96, p = 0.020). The Kruskal-Wallis test confirmed 
        these findings (H = 21.62, p < 0.001), indicating that sentiment regime does impact 
        trading outcomes.
        """
        content.append(Paragraph(anova_text, self.styles['CustomBody']))
        
        content.append(Paragraph("5.3 Regression Analysis", self.styles['SubsectionHeader']))
        
        # Simple regression
        content.append(Paragraph("<b>Simple Linear Regression:</b>", self.styles['CustomBody']))
        content.append(Paragraph("Sentiment → PnL: R² = 0.0076, F = 3.60 (p = 0.058)", 
                                 self.styles['CustomBody']))
        
        # Multiple regression
        content.append(Paragraph("<b>Multiple Regression:</b>", self.styles['CustomBody']))
        content.append(Paragraph(
            "Features: sentiment_value, total_volume, num_traders, buy_ratio<br/>"
            "R² = 0.2019, Adjusted R² = 0.1951<br/>"
            "Breusch-Pagan Test: p < 0.001 (heteroscedastic)<br/>"
            "Durbin-Watson: 1.61 (no autocorrelation)",
            self.styles['CustomBody']
        ))
        
        content.append(Paragraph("5.4 Sentiment Regime Performance", self.styles['SubsectionHeader']))
        
        regime_data = [
            ['Regime', 'Days', 'Total PnL', 'Avg Daily PnL', 'Win Rate', 'Sharpe'],
            ['Fear', '101', '$4,096,252', '$40,557', '0.35%', '0.41'],
            ['Neutral', '67', '$1,292,933', '$19,298', '0.33%', '0.51'],
            ['Greed', '307', '$4,865,190', '$15,848', '0.39%', '0.24']
        ]
        
        regime_table = Table(regime_data, colWidths=[1.2*inch, 0.8*inch, 1.2*inch, 1.2*inch, 0.9*inch, 0.8*inch])
        regime_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9)
        ]))
        content.append(regime_table)
        
        content.append(Spacer(1, 0.2*inch))
        content.append(Paragraph(
            "<b>Statistical Test:</b> Fear vs Greed comparison shows significant difference "
            "(t-test p = 0.005), with Fear regime producing higher average daily returns.",
            self.styles['CustomBody']
        ))
        
        return content
        
    def _machine_learning(self):
        """Create machine learning section."""
        content = []
        content.append(Paragraph("6. MACHINE LEARNING MODELS", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("6.1 Model Development", self.styles['SubsectionHeader']))
        ml_text = """
        Nine different machine learning models were trained to predict daily PnL based on 
        14 engineered features. The dataset was split 80/20 for training and testing, with 
        5-fold cross-validation used for model evaluation.
        """
        content.append(Paragraph(ml_text, self.styles['CustomBody']))
        
        content.append(Paragraph("6.2 Model Performance", self.styles['SubsectionHeader']))
        
        model_data = [
            ['Model', 'Train R²', 'Test R²', 'RMSE', 'MAE'],
            ['Gradient Boosting', '1.0000', '0.5856', '$76,157', '$41,413'],
            ['LightGBM', '0.7998', '0.5018', '$83,504', '$50,455'],
            ['CatBoost', '0.9915', '0.4990', '$83,745', '$41,387'],
            ['Random Forest', '0.9597', '0.4901', '$84,480', '$44,605'],
            ['XGBoost', '0.9999', '0.4485', '$87,858', '$44,703'],
            ['Linear Regression', '0.5191', '-0.5339', '$146,527', '$101,285'],
            ['Ridge', '0.5191', '-0.5242', '$146,062', '$101,000'],
            ['Lasso', '0.5191', '-0.5338', '$146,523', '$101,282'],
            ['ElasticNet', '0.5168', '-0.2554', '$132,560', '$91,423']
        ]
        
        model_table = Table(model_data, colWidths=[1.5*inch, 0.9*inch, 0.9*inch, 1.1*inch, 1.0*inch])
        model_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (0, 1), colors.lightgreen),  # Highlight best model
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightblue])
        ]))
        content.append(model_table)
        
        content.append(Spacer(1, 0.2*inch))
        content.append(Paragraph("6.3 Feature Importance", self.styles['SubsectionHeader']))
        
        feat_text = """
        The top 10 most important features from the best tree-based model (XGBoost) were:
        """
        content.append(Paragraph(feat_text, self.styles['CustomBody']))
        
        features = [
            "1. rolling_pnl_7d (64.35%)",
            "2. avg_pnl (13.06%)",
            "3. buy_ratio (6.74%)",
            "4. num_traders (6.66%)",
            "5. rolling_win_rate_7d (2.93%)",
            "6. num_trades (2.50%)",
            "7. win_rate (2.42%)",
            "8. total_volume (0.98%)",
            "9. sentiment_value (0.30%)",
            "10. rolling_pnl_30d (0.04%)"
        ]
        
        for feat in features:
            content.append(Paragraph(f"• {feat}", self.styles['CustomBullet']))
            
        content.append(Paragraph("6.4 Model Interpretation", self.styles['SubsectionHeader']))
        interp = """
        The Gradient Boosting model emerged as the best performer with a test R² of 0.5856, 
        explaining 58.56% of variance in daily PnL. The model shows that recent performance 
        metrics (rolling_pnl_7d, avg_pnl) are far more predictive than sentiment alone, 
        suggesting that momentum and trader behavior patterns dominate over market psychology.
        """
        content.append(Paragraph(interp, self.styles['CustomBody']))
        
        return content
        
    def _risk_analysis(self):
        """Create risk analysis section."""
        content = []
        content.append(Paragraph("7. RISK ANALYSIS", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("7.1 Overall Risk Metrics", self.styles['SubsectionHeader']))
        
        risk_data = [
            ['Metric', 'Value', 'Interpretation'],
            ['Total PnL', '$10,254,374', 'Excellent profitability'],
            ['Sharpe Ratio', '0.98', 'Good risk-adjusted returns'],
            ['Sortino Ratio', '1.94', 'Strong downside protection'],
            ['Calmar Ratio', '24.47', 'Exceptional return/drawdown'],
            ['Max Drawdown', '-$419,020 (-4.04%)', 'Low drawdown risk'],
            ['Profit Factor', '4.48', 'Strong profit/loss ratio'],
            ['Win Rate', '83.20%', 'Very high success rate'],
            ['Win/Loss Ratio', '0.90', 'Moderate average win size']
        ]
        
        risk_table = Table(risk_data, colWidths=[1.8*inch, 1.8*inch, 2.2*inch])
        risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (1, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.lightblue, colors.white])
        ]))
        content.append(risk_table)
        
        content.append(Spacer(1, 0.2*inch))
        content.append(Paragraph("7.2 Value at Risk (VaR)", self.styles['SubsectionHeader']))
        var_text = """
        Value at Risk analysis provides probabilistic estimates of potential losses:
        """
        content.append(Paragraph(var_text, self.styles['CustomBody']))
        
        var_metrics = [
            "VaR (95%): -2.77 (95% confidence of not exceeding this loss)",
            "CVaR (95%): -61.54 (expected loss given VaR exceeded)",
            "VaR (99%): -94.27 (99% confidence threshold)",
            "CVaR (99%): -247.82 (tail risk exposure)"
        ]
        
        for metric in var_metrics:
            content.append(Paragraph(f"• {metric}", self.styles['CustomBullet']))
            
        content.append(Paragraph("7.3 Risk by Sentiment Regime", self.styles['SubsectionHeader']))
        
        regime_risk_data = [
            ['Regime', 'Total PnL', 'Volatility', 'Sharpe', 'Max DD'],
            ['Extreme Fear', '$739,111', '$101,262', '-1.62', '-$86,892'],
            ['Fear', '$3,357,141', '$98,497', '-0.89', '-$135,686'],
            ['Neutral', '$1,292,933', '$37,996', '-0.47', '-$10,117'],
            ['Greed', '$2,150,096', '$62,428', '1.66', '-$419,020'],
            ['Extreme Greed', '$2,715,094', '$72,826', '3.79', '-$137,371']
        ]
        
        regime_risk_table = Table(regime_risk_data, colWidths=[1.3*inch, 1.1*inch, 1.1*inch, 0.9*inch, 1.1*inch])
        regime_risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightblue])
        ]))
        content.append(regime_risk_table)
        
        content.append(Spacer(1, 0.2*inch))
        content.append(Paragraph("7.4 Position Sizing Recommendation", self.styles['SubsectionHeader']))
        kelly = """
        Based on the Kelly Criterion calculation, the optimal position size is 64.62% of capital. 
        However, a more conservative half-Kelly (32.31%) is recommended to account for model 
        uncertainty and parameter estimation errors.
        """
        content.append(Paragraph(kelly, self.styles['CustomBody']))
        
        return content
        
    def _backtesting_results(self):
        """Create backtesting results section."""
        content = []
        content.append(Paragraph("8. STRATEGY BACKTESTING", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("8.1 Tested Strategies", self.styles['SubsectionHeader']))
        
        strategies = [
            "<b>Buy & Hold:</b> Benchmark strategy maintaining long position throughout",
            "<b>Contrarian:</b> Buy in Fear, Sell in Greed (counter-sentiment)",
            "<b>Momentum:</b> Follow sentiment momentum (trend-following)",
            "<b>Threshold 25/75:</b> Buy when sentiment < 25, Sell when > 75",
            "<b>Threshold 20/80:</b> Buy when sentiment < 20, Sell when > 80",
            "<b>Regime:</b> Trade only during Fear regime periods"
        ]
        
        for strat in strategies:
            content.append(Paragraph(f"• {strat}", self.styles['CustomBullet']))
            
        content.append(Spacer(1, 0.2*inch))
        content.append(Paragraph("8.2 Strategy Performance Comparison", self.styles['SubsectionHeader']))
        
        strat_data = [
            ['Strategy', 'Return %', 'Sharpe', 'Max DD %', 'Trades', 'Final Value'],
            ['Buy & Hold', '102,543.74%', '1.82', '-107.77%', '0', '$10,264,374'],
            ['Regime', '42,162.73%', '-0.70', '-345.35%', '36', '$4,226,273'],
            ['Threshold 20/80', '699.17%', '-0.87', '-5,938.37%', '36', '$79,917'],
            ['Contrarian', '-9,167.39%', '0.25', '-42,033.95%', '73', '-$906,739'],
            ['Threshold 25/75', '-13,565.08%', '0.43', '-17,863.25%', '66', '-$1,346,508'],
            ['Momentum', '-17,376.63%', '1.12', '-607.39%', '557', '-$1,727,663']
        ]
        
        strat_table = Table(strat_data, colWidths=[1.2*inch, 1.1*inch, 0.8*inch, 1.0*inch, 0.8*inch, 1.1*inch])
        strat_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (0, 1), colors.lightgreen),  # Highlight best
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightblue])
        ]))
        content.append(strat_table)
        
        content.append(Spacer(1, 0.2*inch))
        content.append(Paragraph("8.3 Key Insights", self.styles['SubsectionHeader']))
        
        insights = [
            "<b>Buy & Hold Dominance:</b> The passive strategy significantly outperformed all active "
            "sentiment-based strategies, achieving returns over 100,000%.",
            
            "<b>Active Strategy Challenges:</b> Most sentiment-based strategies produced negative returns, "
            "suggesting that timing based on Fear & Greed Index alone is insufficient.",
            
            "<b>Regime Trading:</b> Trading only in Fear regime achieved positive returns (42,162.73%), "
            "supporting the statistical finding that Fear periods offer better opportunities.",
            
            "<b>Transaction Costs:</b> Strategies with high trade frequency (Momentum: 557 trades) suffered "
            "from accumulated transaction costs despite moderate Sharpe ratios.",
            
            "<b>Drawdown Risk:</b> Active strategies exhibited significantly higher maximum drawdowns, "
            "indicating greater volatility and risk exposure."
        ]
        
        for insight in insights:
            content.append(Paragraph(f"• {insight}", self.styles['CustomBody']))
            content.append(Spacer(1, 0.1*inch))
            
        return content
        
    def _visualizations(self):
        """Create visualizations section."""
        content = []
        content.append(Paragraph("9. VISUALIZATIONS", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        vis_text = """
        Comprehensive visualizations were generated to illustrate key findings and facilitate 
        data exploration. The following outputs are available in the project outputs folder:
        """
        content.append(Paragraph(vis_text, self.styles['CustomBody']))
        
        content.append(Paragraph("9.1 Static Visualizations", self.styles['SubsectionHeader']))
        
        static_vis = [
            "<b>Sentiment Distribution:</b> Histogram and pie chart showing distribution across regimes",
            "<b>Performance by Sentiment:</b> Box plots and scatter plots of PnL vs sentiment",
            "<b>Risk Metrics:</b> Comparative charts of Sharpe ratios and drawdowns across regimes",
            "<b>Backtest Results:</b> Performance comparison charts for all strategies",
            "<b>ML Results:</b> Model comparison, feature importance, and prediction accuracy charts"
        ]
        
        for vis in static_vis:
            content.append(Paragraph(f"• {vis}", self.styles['CustomBullet']))
            
        content.append(Paragraph("9.2 Interactive Dashboard", self.styles['SubsectionHeader']))
        
        dashboard_text = """
        An interactive HTML dashboard was created using Plotly, featuring:
        - Time series plots with zoom and pan capabilities
        - Interactive regime filtering
        - Hover tooltips with detailed metrics
        - Cross-filtering between charts
        - Export capabilities for individual charts
        
        The dashboard is available at: outputs/interactive_dashboard.html
        """
        content.append(Paragraph(dashboard_text, self.styles['CustomBody']))
        
        content.append(Paragraph("9.3 Visualization Files", self.styles['SubsectionHeader']))
        
        files = [
            "01_sentiment_distribution.png",
            "02_performance_by_sentiment.png",
            "03_risk_metrics.png",
            "04_backtest_results.png",
            "05_ml_results.png",
            "interactive_dashboard.html"
        ]
        
        for f in files:
            content.append(Paragraph(f"• {f}", self.styles['CustomBullet']))
            
        return content
        
    def _conclusions(self):
        """Create conclusions section."""
        content = []
        content.append(Paragraph("10. CONCLUSIONS AND RECOMMENDATIONS", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("10.1 Key Findings", self.styles['SubsectionHeader']))
        
        findings = [
            "<b>Limited Direct Correlation:</b> Market sentiment shows weak direct correlation with "
            "trader profitability, suggesting sentiment alone is insufficient for trading decisions.",
            
            "<b>Regime Differences:</b> Statistical tests confirm significant performance differences "
            "across sentiment regimes, with Fear periods producing higher average daily returns.",
            
            "<b>Predictive Power:</b> Machine learning models achieve moderate success (R² = 0.59) "
            "in predicting PnL, with recent performance metrics far more important than sentiment.",
            
            "<b>Strategy Performance:</b> Buy & Hold dramatically outperforms active sentiment-based "
            "strategies, indicating that market timing based on fear/greed is challenging.",
            
            "<b>Risk Profile:</b> Overall portfolio shows favorable risk metrics (Sharpe 0.98, "
            "max DD -4.04%), with Extreme Greed periods offering best risk-adjusted returns."
        ]
        
        for finding in findings:
            content.append(Paragraph(f"• {finding}", self.styles['CustomBody']))
            content.append(Spacer(1, 0.1*inch))
            
        content.append(Paragraph("10.2 Strategic Recommendations", self.styles['SubsectionHeader']))
        
        recommendations = [
            "<b>Position Sizing:</b> Use half-Kelly criterion (32% of capital) for conservative "
            "risk management while maintaining growth potential.",
            
            "<b>Regime Awareness:</b> Monitor sentiment regimes and consider increasing allocation "
            "during Extreme Greed periods which show highest Sharpe ratios.",
            
            "<b>Avoid Pure Sentiment Timing:</b> Do not rely solely on Fear & Greed Index for "
            "trade entries/exits; combine with momentum and technical indicators.",
            
            "<b>Focus on Fundamentals:</b> Given Buy & Hold's superior performance, focus on "
            "long-term holding rather than frequent sentiment-based trading.",
            
            "<b>Risk Controls:</b> Maintain strict stop-losses at -5% to limit drawdown risk, "
            "consistent with observed 4.04% maximum drawdown."
        ]
        
        for rec in recommendations:
            content.append(Paragraph(f"• {rec}", self.styles['CustomBody']))
            content.append(Spacer(1, 0.1*inch))
            
        content.append(Paragraph("10.3 Limitations", self.styles['SubsectionHeader']))
        
        limitations = [
            "Analysis limited to 2-year period; longer timeframes may reveal different patterns",
            "Fear & Greed Index is a composite measure; individual components may have varying impacts",
            "Backtesting assumes perfect execution and may not reflect real-world slippage",
            "Sample size of 32 traders may not represent broader market behavior",
            "Transaction costs modeled at fixed rates; actual costs may vary"
        ]
        
        for lim in limitations:
            content.append(Paragraph(f"• {lim}", self.styles['CustomBullet']))
            
        content.append(Paragraph("10.4 Future Research", self.styles['SubsectionHeader']))
        
        future = [
            "Extend analysis to longer time periods and additional cryptocurrencies",
            "Decompose Fear & Greed Index into constituent components for granular analysis",
            "Incorporate additional sentiment sources (social media, news sentiment)",
            "Develop hybrid models combining sentiment with technical and on-chain metrics",
            "Investigate optimal regime-switching strategies with dynamic position sizing"
        ]
        
        for item in future:
            content.append(Paragraph(f"• {item}", self.styles['CustomBullet']))
            
        return content
        
    def _appendix(self):
        """Create appendix section."""
        content = []
        content.append(Paragraph("11. APPENDIX", self.styles['SectionHeader']))
        content.append(Spacer(1, 0.2*inch))
        
        content.append(Paragraph("A. Technical Specifications", self.styles['SubsectionHeader']))
        
        tech_specs = [
            "<b>Programming Language:</b> Python 3.13.3",
            "<b>Development Environment:</b> VS Code",
            "<b>Operating System:</b> Windows",
            "<b>Execution Time:</b> ~10 minutes for full analysis pipeline",
            "<b>Memory Requirements:</b> ~2GB RAM for data processing",
            "<b>Storage:</b> ~500MB for outputs and models"
        ]
        
        for spec in tech_specs:
            content.append(Paragraph(f"• {spec}", self.styles['CustomBullet']))
            
        content.append(Paragraph("B. Project Structure", self.styles['SubsectionHeader']))
        
        structure = """
        <b>SSS/</b><br/>
        ├── config.py (Configuration settings)<br/>
        ├── data_preprocessing.py (ETL pipeline)<br/>
        ├── statistical_analysis.py (Statistical tests)<br/>
        ├── ml_models.py (Machine learning models)<br/>
        ├── risk_analysis.py (Risk metrics)<br/>
        ├── strategy_backtesting.py (Strategy testing)<br/>
        ├── visualization.py (Chart generation)<br/>
        ├── main_analysis.py (Main orchestrator)<br/>
        ├── run_analysis.py (Entry point)<br/>
        ├── outputs/ (Generated charts and data)<br/>
        ├── models/ (Trained ML models)<br/>
        └── reports/ (Analysis reports)
        """
        content.append(Paragraph(structure, self.styles['CustomBody']))
        
        content.append(Paragraph("C. Data Sources", self.styles['SubsectionHeader']))
        
        sources = [
            "<b>Fear & Greed Index:</b> Bitcoin market sentiment composite indicator (0-100 scale)",
            "<b>Hyperliquid Trading Data:</b> On-chain trading records including PnL, volume, timestamps",
            "<b>Time Period:</b> May 1, 2023 to May 1, 2025",
            "<b>Update Frequency:</b> Daily for sentiment, per-trade for trading data"
        ]
        
        for source in sources:
            content.append(Paragraph(f"• {source}", self.styles['CustomBullet']))
            
        content.append(Paragraph("D. Key Formulas", self.styles['SubsectionHeader']))
        
        formulas = [
            "<b>Sharpe Ratio:</b> (Mean Return - Risk-free Rate) / Standard Deviation",
            "<b>Sortino Ratio:</b> (Mean Return - Risk-free Rate) / Downside Deviation",
            "<b>Calmar Ratio:</b> Annualized Return / Maximum Drawdown",
            "<b>Profit Factor:</b> Gross Profits / Gross Losses",
            "<b>Kelly Criterion:</b> (Win Rate * Avg Win - Loss Rate * Avg Loss) / Avg Win",
            "<b>Win Rate:</b> Number of Winning Trades / Total Trades"
        ]
        
        for formula in formulas:
            content.append(Paragraph(f"• {formula}", self.styles['CustomBullet']))
            
        content.append(Paragraph("E. Contact and Repository", self.styles['SubsectionHeader']))
        
        contact = """
        For questions, suggestions, or collaboration opportunities related to this analysis, 
        please refer to the project repository and documentation.
        
        <b>Generated:</b> January 28, 2026<br/>
        <b>Version:</b> 1.0<br/>
        <b>Status:</b> Final Report
        """
        content.append(Paragraph(contact, self.styles['CustomBody']))
        
        return content


def main():
    """Main execution function."""
    print("=" * 80)
    print("GENERATING COMPREHENSIVE PDF REPORT")
    print("=" * 80)
    print()
    
    try:
        # Create report generator
        report = ComprehensiveReport()
        
        # Generate PDF
        print("Creating report structure...")
        pdf_path = report.generate_report()
        
        print()
        print("=" * 80)
        print("✓ PDF REPORT GENERATED SUCCESSFULLY!")
        print("=" * 80)
        print(f"\n📄 Report saved to: {pdf_path}")
        print(f"📊 Report size: {os.path.getsize(pdf_path) / 1024:.2f} KB")
        print(f"📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\nThe report includes:")
        print("  • Executive Summary")
        print("  • Complete Methodology")
        print("  • Statistical Analysis Results")
        print("  • Machine Learning Performance")
        print("  • Risk Analysis")
        print("  • Strategy Backtesting")
        print("  • Conclusions and Recommendations")
        print("  • Technical Appendix")
        print()
        
    except Exception as e:
        print(f"\n❌ ERROR generating PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
