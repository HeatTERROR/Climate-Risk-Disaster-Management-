import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import streamlit as st
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import io
import base64
import json

class ReportGenerator:
    """Generates comprehensive reports for climate risk analysis"""
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.custom_styles = self._create_custom_styles()
    
    def _create_custom_styles(self):
        """Create custom styles for reports"""
        custom_styles = {}
        
        # Title style
        custom_styles['CustomTitle'] = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.darkblue,
            alignment=1  # Center alignment
        )
        
        # Heading style
        custom_styles['CustomHeading'] = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading1'],
            fontSize=16,
            spaceAfter=12,
            textColor=colors.darkred,
            borderWidth=1,
            borderColor=colors.darkred,
            borderPadding=5
        )
        
        # Risk level styles
        custom_styles['HighRisk'] = ParagraphStyle(
            'HighRisk',
            parent=self.styles['Normal'],
            textColor=colors.red,
            fontName='Helvetica-Bold'
        )
        
        custom_styles['MediumRisk'] = ParagraphStyle(
            'MediumRisk',
            parent=self.styles['Normal'],
            textColor=colors.orange,
            fontName='Helvetica-Bold'
        )
        
        custom_styles['LowRisk'] = ParagraphStyle(
            'LowRisk',
            parent=self.styles['Normal'],
            textColor=colors.green,
            fontName='Helvetica-Bold'
        )
        
        return custom_styles
    
    def generate_risk_assessment_report(self, risk_data: pd.DataFrame, 
                                      regional_stats: Dict,
                                      alert_summary: Dict) -> bytes:
        """Generate comprehensive risk assessment PDF report"""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        story = []
        
        # Title
        title = Paragraph("Climate Risk Assessment Report", self.custom_styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 20))
        
        # Report metadata
        report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metadata_text = f"""
        <b>Report Generated:</b> {report_date}<br/>
        <b>Analysis Period:</b> {datetime.now().strftime("%Y-%m-%d")}<br/>
        <b>Total Locations Analyzed:</b> {len(risk_data)}<br/>
        <b>Active Alerts:</b> {alert_summary.get('total_active', 0)}
        """
        story.append(Paragraph(metadata_text, self.styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Executive Summary
        story.append(Paragraph("Executive Summary", self.custom_styles['CustomHeading']))
        
        # Calculate summary statistics
        high_risk_count = len(risk_data[risk_data.get('composite_risk', pd.Series([0])) >= 70])
        avg_risk = risk_data.get('composite_risk', pd.Series([0])).mean()
        
        summary_text = f"""
        This report presents a comprehensive analysis of climate-related disaster risks across {len(risk_data)} locations. 
        The analysis reveals an average risk score of {avg_risk:.1f}%, with {high_risk_count} locations classified as high risk (≥70%). 
        Current alert status shows {alert_summary.get('critical_alerts', 0)} critical alerts and 
        {alert_summary.get('high_alerts', 0)} high-priority alerts requiring immediate attention.
        """
        story.append(Paragraph(summary_text, self.styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Risk Distribution Table
        story.append(Paragraph("Risk Level Distribution", self.custom_styles['CustomHeading']))
        
        # Create risk distribution data
        risk_levels = ['Low (0-30%)', 'Medium (30-60%)', 'High (60-80%)', 'Critical (80-100%)']
        risk_counts = [
            len(risk_data[risk_data.get('composite_risk', pd.Series([0])) < 30]),
            len(risk_data[(risk_data.get('composite_risk', pd.Series([0])) >= 30) & 
                         (risk_data.get('composite_risk', pd.Series([0])) < 60)]),
            len(risk_data[(risk_data.get('composite_risk', pd.Series([0])) >= 60) & 
                         (risk_data.get('composite_risk', pd.Series([0])) < 80)]),
            len(risk_data[risk_data.get('composite_risk', pd.Series([0])) >= 80])
        ]
        
        risk_table_data = [['Risk Level', 'Count', 'Percentage']]
        total_locations = len(risk_data)
        
        for level, count in zip(risk_levels, risk_counts):
            percentage = (count / total_locations * 100) if total_locations > 0 else 0
            risk_table_data.append([level, str(count), f"{percentage:.1f}%"])
        
        risk_table = Table(risk_table_data)
        risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(risk_table)
        story.append(Spacer(1, 20))
        
        # Regional Analysis
        if regional_stats:
            story.append(Paragraph("Regional Risk Analysis", self.custom_styles['CustomHeading']))
            
            regional_table_data = [['Region', 'Avg Risk Score', 'High Risk Locations', 'Dominant Risk Type']]
            
            for region, stats in regional_stats.items():
                avg_risk = stats.get('avg_composite_risk', 0)
                high_risk_locs = stats.get('high_risk_locations', 0)
                dominant_risks = stats.get('dominant_risks', {})
                dominant_risk = max(dominant_risks, key=dominant_risks.get) if dominant_risks else 'N/A'
                
                regional_table_data.append([
                    region,
                    f"{avg_risk:.1f}%",
                    str(high_risk_locs),
                    dominant_risk.title()
                ])
            
            regional_table = Table(regional_table_data)
            regional_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            story.append(regional_table)
            story.append(Spacer(1, 20))
        
        # Active Alerts Section
        story.append(Paragraph("Current Alert Status", self.custom_styles['CustomHeading']))
        
        alert_text = f"""
        <b>Total Active Alerts:</b> {alert_summary.get('total_active', 0)}<br/>
        <b>Critical Alerts:</b> {alert_summary.get('critical_alerts', 0)}<br/>
        <b>High Priority Alerts:</b> {alert_summary.get('high_alerts', 0)}<br/>
        <b>Medium Priority Alerts:</b> {alert_summary.get('medium_alerts', 0)}<br/>
        <b>Recent Activity (24h):</b> {alert_summary.get('recent_24h', 0)}
        """
        story.append(Paragraph(alert_text, self.styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Recommendations Section
        story.append(Paragraph("Recommendations", self.custom_styles['CustomHeading']))
        
        recommendations = self._generate_report_recommendations(risk_data, alert_summary)
        for rec in recommendations:
            story.append(Paragraph(f"• {rec}", self.styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Footer
        footer_text = f"""
        <i>This report was generated automatically by the Climate Risk & Disaster Management System.<br/>
        For questions or additional analysis, please contact the emergency management team.</i>
        """
        story.append(Paragraph(footer_text, self.styles['Italic']))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    
    def _generate_report_recommendations(self, risk_data: pd.DataFrame, 
                                       alert_summary: Dict) -> List[str]:
        """Generate recommendations based on risk analysis"""
        recommendations = []
        
        # High risk locations
        high_risk_count = len(risk_data[risk_data.get('composite_risk', pd.Series([0])) >= 70])
        if high_risk_count > 0:
            recommendations.append(f"Immediate attention required for {high_risk_count} high-risk locations")
        
        # Critical alerts
        if alert_summary.get('critical_alerts', 0) > 0:
            recommendations.append("Activate emergency response protocols for critical alerts")
        
        # Recent activity
        if alert_summary.get('recent_24h', 0) > 5:
            recommendations.append("Increased monitoring recommended due to high recent alert activity")
        
        # General recommendations
        recommendations.extend([
            "Continue regular monitoring of weather conditions and risk indicators",
            "Ensure emergency response teams are prepared and equipped",
            "Review and update evacuation plans for high-risk areas",
            "Maintain communication channels with local authorities and residents"
        ])
        
        return recommendations
    
    def export_data_to_csv(self, data: pd.DataFrame, filename: str = None) -> bytes:
        """Export DataFrame to CSV format"""
        if filename is None:
            filename = f"climate_risk_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        buffer = io.StringIO()
        data.to_csv(buffer, index=False)
        return buffer.getvalue().encode('utf-8')
    
    def export_data_to_excel(self, data_dict: Dict[str, pd.DataFrame], 
                           filename: str = None) -> bytes:
        """Export multiple DataFrames to Excel with multiple sheets"""
        if filename is None:
            filename = f"climate_risk_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        
        buffer = io.BytesIO()
        
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            for sheet_name, df in data_dict.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        buffer.seek(0)
        return buffer.getvalue()
    
    def generate_alert_report(self, alerts_data: List[Dict]) -> bytes:
        """Generate detailed alert report"""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        story = []
        
        # Title
        title = Paragraph("Active Alerts Report", self.custom_styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 20))
        
        # Report metadata
        report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metadata_text = f"""
        <b>Report Generated:</b> {report_date}<br/>
        <b>Total Active Alerts:</b> {len(alerts_data)}
        """
        story.append(Paragraph(metadata_text, self.styles['Normal']))
        story.append(Spacer(1, 20))
        
        if not alerts_data:
            story.append(Paragraph("No active alerts at this time.", self.styles['Normal']))
        else:
            # Group alerts by level
            alerts_by_level = {}
            for alert in alerts_data:
                level = alert.get('alert_level', 'unknown')
                if level not in alerts_by_level:
                    alerts_by_level[level] = []
                alerts_by_level[level].append(alert)
            
            # Display alerts by priority
            for level in ['critical', 'high', 'medium', 'low']:
                if level in alerts_by_level:
                    story.append(Paragraph(f"{level.title()} Priority Alerts", 
                                         self.custom_styles['CustomHeading']))
                    
                    for alert in alerts_by_level[level]:
                        alert_text = f"""
                        <b>Region:</b> {alert.get('region', 'Unknown')}<br/>
                        <b>Risk Type:</b> {alert.get('risk_type', 'Unknown').title()}<br/>
                        <b>Risk Score:</b> {alert.get('risk_value', 0):.1f}%<br/>
                        <b>Timestamp:</b> {alert.get('timestamp', 'Unknown')}<br/>
                        """
                        
                        # Apply appropriate style based on level
                        if level == 'critical':
                            style = self.custom_styles['HighRisk']
                        elif level == 'high':
                            style = self.custom_styles['MediumRisk']
                        else:
                            style = self.styles['Normal']
                        
                        story.append(Paragraph(alert_text, style))
                        
                        # Add recommendations
                        if 'recommendations' in alert:
                            story.append(Paragraph("<b>Recommended Actions:</b>", self.styles['Normal']))
                            for rec in alert['recommendations'][:3]:  # Top 3 recommendations
                                story.append(Paragraph(f"• {rec}", self.styles['Normal']))
                        
                        story.append(Spacer(1, 10))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    
    def create_dashboard_summary(self, risk_data: pd.DataFrame,
                               alert_summary: Dict,
                               model_performance: Dict) -> Dict:
        """Create summary statistics for dashboard display"""
        summary = {
            'generation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_locations': len(risk_data),
            'average_risk_score': risk_data.get('composite_risk', pd.Series([0])).mean(),
            'high_risk_locations': len(risk_data[risk_data.get('composite_risk', pd.Series([0])) >= 70]),
            'alert_summary': alert_summary
        }
        
        # Risk distribution
        summary['risk_distribution'] = {
            'low': len(risk_data[risk_data.get('composite_risk', pd.Series([0])) < 30]),
            'medium': len(risk_data[(risk_data.get('composite_risk', pd.Series([0])) >= 30) & 
                                   (risk_data.get('composite_risk', pd.Series([0])) < 70)]),
            'high': len(risk_data[risk_data.get('composite_risk', pd.Series([0])) >= 70])
        }
        
        # Model performance summary
        if model_performance:
            summary['model_performance'] = {
                'total_models': len(model_performance),
                'average_accuracy': np.mean([perf.get('test_accuracy', 0) 
                                           for perf in model_performance.values() 
                                           if 'test_accuracy' in perf])
            }
        
        return summary
    
    def generate_json_export(self, data: Dict) -> str:
        """Export data as JSON string"""
        # Convert datetime objects to strings for JSON serialization
        def json_serializer(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            elif isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            return str(obj)
        
        return json.dumps(data, default=json_serializer, indent=2)
    
    def create_download_link(self, data: bytes, filename: str, 
                           file_type: str = "application/octet-stream") -> str:
        """Create download link for Streamlit"""
        b64 = base64.b64encode(data).decode()
        return f'<a href="data:{file_type};base64,{b64}" download="{filename}">Download {filename}</a>'
