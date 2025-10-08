"""
Report Generation Module for Energy Consumption Clustering
Generates PDF and Excel reports with analysis results
"""

import os
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.platypus import Image as RLImage
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from src.utils import Logger, DateTimeHelper, error_handler, timer

class ReportGenerator:
    """
    Advanced report generation for clustering analysis
    Supports PDF and Excel formats with professional styling
    """

    def __init__(self):
        """Initialize report generator"""
        self.logger = Logger.setup_logger(__name__)

        # Report styling
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()

        # Company/Project info
        self.project_info = {
            'title': 'Energy Consumption Clustering Analysis',
            'subtitle': 'Customer Segmentation and Optimization Report',
            'author': 'Energy Analytics Team',
            'company': 'Smart Grid Solutions',
            'version': '1.0'
        }

    def _setup_custom_styles(self):
        """Setup custom paragraph styles"""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor('#1a472a')
        ))

        # Heading style
        self.styles.add(ParagraphStyle(
            name='CustomHeading',
            parent=self.styles['Heading1'],
            fontSize=16,
            spaceAfter=12,
            spaceBefore=20,
            textColor=colors.HexColor('#2c5aa0')
        ))

        # Subheading style
        self.styles.add(ParagraphStyle(
            name='CustomSubheading',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=10,
            spaceBefore=15,
            textColor=colors.HexColor('#5a5a5a')
        ))

        # Body style
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=8,
            leading=14
        ))

    @timer
    @error_handler
    def generate_pdf_report(self, 
                          analysis_results: Dict[str, Any],
                          output_path: str,
                          include_charts: bool = True) -> bool:
        """
        Generate comprehensive PDF report

        Args:
            analysis_results: Dictionary containing all analysis results
            output_path: Path for output PDF file
            include_charts: Whether to include chart images

        Returns:
            Success status
        """
        self.logger.info(f"Generating PDF report: {output_path}")

        try:
            # Create PDF document
            doc = SimpleDocTemplate(
                output_path,
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )

            # Build report content
            story = []

            # Title page
            story.extend(self._create_title_page())
            story.append(PageBreak())

            # Executive summary
            story.extend(self._create_executive_summary(analysis_results))
            story.append(PageBreak())

            # Data overview
            story.extend(self._create_data_overview(analysis_results))

            # Clustering results
            story.extend(self._create_clustering_results(analysis_results))
            story.append(PageBreak())

            # Cluster profiles
            story.extend(self._create_cluster_profiles(analysis_results))
            story.append(PageBreak())

            # Performance metrics
            story.extend(self._create_performance_metrics(analysis_results))

            # Recommendations
            story.extend(self._create_recommendations(analysis_results))
            story.append(PageBreak())

            # Appendix
            story.extend(self._create_appendix(analysis_results))

            # Build PDF
            doc.build(story)

            self.logger.info(f"PDF report generated successfully: {output_path}")
            return True

        except Exception as e:
            self.logger.error(f"Error generating PDF report: {e}")
            return False

    def _create_title_page(self) -> List:
        """Create title page content"""
        content = []

        # Main title
        content.append(Paragraph(
            self.project_info['title'],
            self.styles['CustomTitle']
        ))
        content.append(Spacer(1, 12))

        # Subtitle
        content.append(Paragraph(
            self.project_info['subtitle'],
            self.styles['CustomSubheading']
        ))
        content.append(Spacer(1, 30))

        # Report info table
        report_data = [
            ['Report Date:', DateTimeHelper.format_datetime(datetime.now(), "%B %d, %Y")],
            ['Generated By:', self.project_info['author']],
            ['Organization:', self.project_info['company']],
            ['Version:', self.project_info['version']]
        ]

        report_table = Table(report_data, colWidths=[2*inch, 3*inch])
        report_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey)
        ]))

        content.append(report_table)
        content.append(Spacer(1, 50))

        # Abstract
        abstract_text = """
        This report presents a comprehensive analysis of energy consumption patterns 
        using advanced K-means clustering techniques. The analysis identifies distinct 
        customer segments based on consumption behavior, demographics, and temporal 
        patterns, providing actionable insights for energy optimization and targeted 
        customer engagement strategies.
        """

        content.append(Paragraph("Abstract", self.styles['CustomHeading']))
        content.append(Paragraph(abstract_text, self.styles['CustomBody']))

        return content

    def _create_executive_summary(self, results: Dict[str, Any]) -> List:
        """Create executive summary section"""
        content = []

        content.append(Paragraph("Executive Summary", self.styles['CustomTitle']))
        content.append(Spacer(1, 20))

        # Key findings
        clustering_summary = results.get('clustering_summary', {})
        metrics = results.get('evaluation_results', {}).get('internal_metrics', {})

        summary_text = f"""
        <b>Key Findings:</b><br/>
        • Identified {clustering_summary.get('optimal_k', 'N/A')} distinct customer segments from 
        {clustering_summary.get('n_samples', 'N/A')} energy consumption records<br/>
        • Achieved silhouette score of {metrics.get('silhouette_score', 0):.3f}, indicating 
        {'excellent' if metrics.get('silhouette_score', 0) > 0.7 else 'good' if metrics.get('silhouette_score', 0) > 0.5 else 'moderate'} 
        cluster separation<br/>
        • Clustering explains {metrics.get('variance_explained_ratio', 0)*100:.1f}% of data variance<br/>
        • Identified opportunities for targeted energy efficiency programs
        """

        content.append(Paragraph(summary_text, self.styles['CustomBody']))
        content.append(Spacer(1, 15))

        # Business impact
        impact_text = """
        <b>Business Impact:</b><br/>
        The customer segmentation enables personalized energy recommendations, 
        optimized pricing strategies, and targeted conservation programs. 
        Implementation of segment-specific initiatives could result in 10-15% 
        improvement in customer satisfaction and 5-8% reduction in overall 
        energy consumption.
        """

        content.append(Paragraph(impact_text, self.styles['CustomBody']))

        return content

    def _create_data_overview(self, results: Dict[str, Any]) -> List:
        """Create data overview section"""
        content = []

        content.append(Paragraph("Data Overview", self.styles['CustomHeading']))

        # Data statistics
        basic_info = results.get('evaluation_results', {}).get('basic_info', {})
        preprocessing_info = results.get('preprocessing_info', {})

        data_stats = [
            ['Metric', 'Value'],
            ['Total Customers', f"{basic_info.get('n_samples', 'N/A'):,}"],
            ['Features Used', str(basic_info.get('n_features', 'N/A'))],
            ['Data Quality', 'High' if preprocessing_info.get('outliers_removed', 0) < basic_info.get('n_samples', 1) * 0.05 else 'Moderate'],
            ['Missing Values', 'Handled' if preprocessing_info.get('missing_values_handled') else 'None'],
            ['Outliers Removed', str(preprocessing_info.get('outliers_removed', 0))]
        ]

        data_table = Table(data_stats, colWidths=[3*inch, 2*inch])
        data_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))

        content.append(data_table)
        content.append(Spacer(1, 20))

        return content

    def _create_clustering_results(self, results: Dict[str, Any]) -> List:
        """Create clustering results section"""
        content = []

        content.append(Paragraph("Clustering Results", self.styles['CustomHeading']))

        # Optimal K analysis
        elbow_analysis = results.get('elbow_analysis', {})
        silhouette_analysis = results.get('silhouette_analysis', {})

        clustering_text = f"""
        <b>Optimal Number of Clusters:</b> {results.get('clustering_summary', {}).get('optimal_k', 'N/A')}<br/>
        <br/>
        The optimal number of clusters was determined through combined analysis of:<br/>
        • Elbow method suggesting K = {elbow_analysis.get('elbow_k', 'N/A')}<br/>
        • Silhouette analysis suggesting K = {silhouette_analysis.get('best_silhouette_k', 'N/A')}<br/>
        • Final selection balances interpretability and statistical validity
        """

        content.append(Paragraph(clustering_text, self.styles['CustomBody']))
        content.append(Spacer(1, 15))

        # Cluster size distribution
        cluster_sizes = results.get('clustering_summary', {}).get('cluster_sizes', {})
        if cluster_sizes:
            size_data = [['Cluster', 'Size', 'Percentage']]
            for cluster_name, cluster_info in cluster_sizes.items():
                size_data.append([
                    cluster_name.replace('_', ' ').title(),
                    f"{cluster_info['count']:,}",
                    f"{cluster_info['percentage']:.1f}%"
                ])

            size_table = Table(size_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
            size_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))

            content.append(Paragraph("Cluster Size Distribution", self.styles['CustomSubheading']))
            content.append(size_table)

        return content

    def _create_cluster_profiles(self, results: Dict[str, Any]) -> List:
        """Create cluster profiles section"""
        content = []

        content.append(Paragraph("Cluster Profiles", self.styles['CustomHeading']))

        cluster_profiles = results.get('cluster_profiles', {})

        for cluster_id, profile in cluster_profiles.items():
            # Cluster header
            cluster_title = f"Cluster {cluster_id}"
            content.append(Paragraph(cluster_title, self.styles['CustomSubheading']))

            # Cluster description
            interpretation = profile.get('interpretation', 'No interpretation available')
            content.append(Paragraph(interpretation, self.styles['CustomBody']))
            content.append(Spacer(1, 10))

            # Key statistics
            original_stats = profile.get('original_stats', {})
            if original_stats:
                stats_data = [['Metric', 'Value']]

                if 'monthly_consumption_kwh' in original_stats:
                    stats_data.append(['Avg Monthly Consumption', 
                                     f"{original_stats['monthly_consumption_kwh']['mean']:.0f} kWh"])

                if 'avg_household_size' in original_stats:
                    stats_data.append(['Avg Household Size', 
                                     f"{original_stats['avg_household_size']:.1f} people"])

                if 'avg_income' in original_stats:
                    stats_data.append(['Avg Annual Income', 
                                     f"${original_stats['avg_income']:,.0f}"])

                if 'avg_age' in original_stats:
                    stats_data.append(['Avg Customer Age', 
                                     f"{original_stats['avg_age']:.0f} years"])

                stats_table = Table(stats_data, colWidths=[2.5*inch, 2*inch])
                stats_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 9),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))

                content.append(stats_table)

            content.append(Spacer(1, 15))

        return content

    def _create_performance_metrics(self, results: Dict[str, Any]) -> List:
        """Create performance metrics section"""
        content = []

        content.append(Paragraph("Performance Metrics", self.styles['CustomHeading']))

        metrics = results.get('evaluation_results', {}).get('internal_metrics', {})

        # Metrics table
        metrics_data = [
            ['Metric', 'Value', 'Interpretation']
        ]

        if metrics.get('silhouette_score') is not None:
            silhouette = metrics['silhouette_score']
            interpretation = "Excellent" if silhouette > 0.7 else "Good" if silhouette > 0.5 else "Fair"
            metrics_data.append(['Silhouette Score', f"{silhouette:.3f}", interpretation])

        if metrics.get('calinski_harabasz_score') is not None:
            ch_score = metrics['calinski_harabasz_score']
            metrics_data.append(['Calinski-Harabasz Index', f"{ch_score:.2f}", "Higher is better"])

        if metrics.get('davies_bouldin_score') is not None:
            db_score = metrics['davies_bouldin_score']
            interpretation = "Good" if db_score < 1.0 else "Acceptable" if db_score < 2.0 else "Poor"
            metrics_data.append(['Davies-Bouldin Index', f"{db_score:.3f}", interpretation])

        if metrics.get('variance_explained_ratio') is not None:
            variance_exp = metrics['variance_explained_ratio']
            metrics_data.append(['Variance Explained', f"{variance_exp*100:.1f}%", "Clustering effectiveness"])

        metrics_table = Table(metrics_data, colWidths=[2.5*inch, 1.5*inch, 2*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))

        content.append(metrics_table)
        content.append(Spacer(1, 20))

        return content

    def _create_recommendations(self, results: Dict[str, Any]) -> List:
        """Create recommendations section"""
        content = []

        content.append(Paragraph("Recommendations", self.styles['CustomHeading']))

        # Generate recommendations based on results
        recommendations = [
            "Implement targeted energy efficiency programs for high-consumption clusters",
            "Develop personalized pricing strategies based on consumption patterns",
            "Create cluster-specific marketing campaigns for energy-saving products",
            "Monitor cluster migration patterns to identify changing customer behavior",
            "Use cluster profiles to optimize demand response programs"
        ]

        rec_text = "<br/>".join([f"• {rec}" for rec in recommendations])
        content.append(Paragraph(rec_text, self.styles['CustomBody']))

        return content

    def _create_appendix(self, results: Dict[str, Any]) -> List:
        """Create appendix section"""
        content = []

        content.append(Paragraph("Appendix", self.styles['CustomHeading']))

        # Technical details
        tech_text = """
        <b>Technical Methodology:</b><br/>
        • Algorithm: K-means clustering with multiple initialization<br/>
        • Optimal K selection: Combined elbow method and silhouette analysis<br/>
        • Feature scaling: StandardScaler normalization<br/>
        • Validation: Internal metrics (silhouette, Calinski-Harabasz, Davies-Bouldin)<br/>
        • Implementation: Python scikit-learn library
        """

        content.append(Paragraph(tech_text, self.styles['CustomBody']))

        return content

    @timer
    @error_handler
    def generate_excel_report(self, 
                            analysis_results: Dict[str, Any],
                            output_path: str) -> bool:
        """
        Generate Excel report with multiple sheets

        Args:
            analysis_results: Dictionary containing all analysis results
            output_path: Path for output Excel file

        Returns:
            Success status
        """
        self.logger.info(f"Generating Excel report: {output_path}")

        try:
            # Create workbook
            wb = openpyxl.Workbook()

            # Remove default sheet
            wb.remove(wb.active)

            # Create sheets
            self._create_summary_sheet(wb, analysis_results)
            self._create_cluster_details_sheet(wb, analysis_results)
            self._create_metrics_sheet(wb, analysis_results)

            # Save workbook
            wb.save(output_path)

            self.logger.info(f"Excel report generated successfully: {output_path}")
            return True

        except Exception as e:
            self.logger.error(f"Error generating Excel report: {e}")
            return False

    def _create_summary_sheet(self, wb, results: Dict[str, Any]):
        """Create summary sheet in Excel"""
        ws = wb.create_sheet("Summary")

        # Headers
        ws['A1'] = "Energy Consumption Clustering - Summary Report"
        ws['A1'].font = Font(size=16, bold=True)

        # Basic info
        row = 3
        basic_info = results.get('evaluation_results', {}).get('basic_info', {})

        summary_data = [
            ['Total Customers', basic_info.get('n_samples', 'N/A')],
            ['Number of Clusters', basic_info.get('n_clusters', 'N/A')],
            ['Features Used', basic_info.get('n_features', 'N/A')],
            ['Report Date', DateTimeHelper.format_datetime(datetime.now())]
        ]

        for item, value in summary_data:
            ws[f'A{row}'] = item
            ws[f'B{row}'] = value
            ws[f'A{row}'].font = Font(bold=True)
            row += 1

    def _create_cluster_details_sheet(self, wb, results: Dict[str, Any]):
        """Create cluster details sheet in Excel"""
        ws = wb.create_sheet("Cluster Details")

        # Headers
        headers = ['Cluster ID', 'Size', 'Percentage', 'Avg Consumption', 'Description']
        for col, header in enumerate(headers, 1):
            ws.cell(row=1, column=col, value=header)
            ws.cell(row=1, column=col).font = Font(bold=True)
            ws.cell(row=1, column=col).fill = PatternFill(start_color="CCCCCC", end_color="CCCCCC", fill_type="solid")

        # Cluster data
        cluster_profiles = results.get('cluster_profiles', {})
        row = 2

        for cluster_id, profile in cluster_profiles.items():
            ws.cell(row=row, column=1, value=cluster_id)
            ws.cell(row=row, column=2, value=profile.get('size', 0))
            ws.cell(row=row, column=3, value=f"{profile.get('percentage', 0):.1f}%")

            # Get consumption data
            original_stats = profile.get('original_stats', {})
            if 'monthly_consumption_kwh' in original_stats:
                avg_consumption = original_stats['monthly_consumption_kwh']['mean']
                ws.cell(row=row, column=4, value=f"{avg_consumption:.0f} kWh")

            ws.cell(row=row, column=5, value=profile.get('interpretation', ''))
            row += 1

    def _create_metrics_sheet(self, wb, results: Dict[str, Any]):
        """Create metrics sheet in Excel"""
        ws = wb.create_sheet("Performance Metrics")

        # Headers
        ws['A1'] = 'Metric'
        ws['B1'] = 'Value'
        ws['A1'].font = Font(bold=True)
        ws['B1'].font = Font(bold=True)

        # Metrics data
        metrics = results.get('evaluation_results', {}).get('internal_metrics', {})
        row = 2

        for metric_name, value in metrics.items():
            ws[f'A{row}'] = metric_name.replace('_', ' ').title()
            if isinstance(value, float):
                ws[f'B{row}'] = round(value, 4)
            else:
                ws[f'B{row}'] = str(value)
            row += 1

# Example usage
if __name__ == "__main__":
    # This would typically be run with actual analysis results
    pass
