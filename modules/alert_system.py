import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import streamlit as st
import json

class AlertSystem:
    """Manages alert generation, notifications, and recommendations"""
    
    def __init__(self):
        self.alert_thresholds = {
            'flood': {'critical': 90, 'high': 70, 'medium': 50},
            'drought': {'critical': 85, 'high': 65, 'medium': 45},
            'wildfire': {'critical': 95, 'high': 80, 'medium': 60},
            'hurricane': {'critical': 88, 'high': 72, 'medium': 55}
        }
        
        self.active_alerts = []
        self.alert_history = []
        
        self.recommendations = {
            'flood': {
                'critical': [
                    "EVACUATE IMMEDIATELY to higher ground",
                    "Avoid driving through flooded roads",
                    "Move to upper floors of buildings",
                    "Contact emergency services if trapped",
                    "Monitor emergency broadcasts for updates"
                ],
                'high': [
                    "Prepare for possible evacuation",
                    "Move valuables to higher locations",
                    "Avoid low-lying areas",
                    "Keep emergency kit ready",
                    "Stay informed about water levels"
                ],
                'medium': [
                    "Monitor weather conditions closely",
                    "Prepare emergency supplies",
                    "Check drainage systems around property",
                    "Review evacuation routes"
                ]
            },
            'drought': {
                'critical': [
                    "Implement severe water restrictions",
                    "Use only essential water for drinking and sanitation",
                    "Seek alternative water sources",
                    "Protect livestock and crops",
                    "Follow local water emergency protocols"
                ],
                'high': [
                    "Reduce water consumption by 50%",
                    "Prioritize water for essential needs",
                    "Implement water conservation measures",
                    "Monitor water reserves daily",
                    "Prepare for potential water shortages"
                ],
                'medium': [
                    "Reduce non-essential water usage",
                    "Fix any water leaks immediately",
                    "Use water-efficient appliances",
                    "Collect and store rainwater if possible"
                ]
            },
            'wildfire': {
                'critical': [
                    "EVACUATE IMMEDIATELY if ordered",
                    "Follow designated evacuation routes",
                    "Take only essential items",
                    "Close all windows and doors",
                    "Turn off gas and electricity if time permits"
                ],
                'high': [
                    "Prepare for immediate evacuation",
                    "Create defensible space around property",
                    "Remove flammable materials from vicinity",
                    "Keep vehicles fueled and ready",
                    "Monitor fire department communications"
                ],
                'medium': [
                    "Clear vegetation from around buildings",
                    "Prepare evacuation kit",
                    "Monitor fire weather conditions",
                    "Avoid outdoor burning activities"
                ]
            },
            'hurricane': {
                'critical': [
                    "TAKE SHELTER IMMEDIATELY in sturdy building",
                    "Stay away from windows and doors",
                    "Move to interior room on lowest floor",
                    "Avoid flooded areas after storm passes",
                    "Do not go outside until all-clear is given"
                ],
                'high': [
                    "Complete final storm preparations",
                    "Secure or bring in outdoor objects",
                    "Fill bathtubs and containers with water",
                    "Charge all electronic devices",
                    "Review shelter plans with family"
                ],
                'medium': [
                    "Monitor storm track and intensity",
                    "Prepare emergency supplies",
                    "Secure outdoor furniture and equipment",
                    "Review evacuation routes"
                ]
            }
        }
    
    def evaluate_risk_levels(self, df: pd.DataFrame) -> List[Dict]:
        """Evaluate current risk levels and generate alerts"""
        new_alerts = []
        
        risk_columns = [col for col in df.columns if col.endswith('_risk')]
        
        for idx, row in df.iterrows():
            location = f"Lat: {row.get('latitude', 'N/A')}, Lon: {row.get('longitude', 'N/A')}"
            region = row.get('region', f'Location {idx}')
            
            for risk_col in risk_columns:
                risk_type = risk_col.replace('_risk', '')
                risk_value = row[risk_col]
                
                if risk_type in self.alert_thresholds:
                    thresholds = self.alert_thresholds[risk_type]
                    
                    alert_level = None
                    if risk_value >= thresholds['critical']:
                        alert_level = 'critical'
                    elif risk_value >= thresholds['high']:
                        alert_level = 'high'
                    elif risk_value >= thresholds['medium']:
                        alert_level = 'medium'
                    
                    if alert_level:
                        alert = {
                            'id': f"{risk_type}_{region}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                            'timestamp': datetime.now(),
                            'region': region,
                            'location': location,
                            'risk_type': risk_type,
                            'risk_value': risk_value,
                            'alert_level': alert_level,
                            'status': 'active',
                            'recommendations': self.recommendations[risk_type][alert_level]
                        }
                        new_alerts.append(alert)
        
        # Add new alerts to active alerts
        self.active_alerts.extend(new_alerts)
        
        # Remove duplicate alerts (same type and region)
        self.active_alerts = self._remove_duplicate_alerts(self.active_alerts)
        
        return new_alerts
    
    def _remove_duplicate_alerts(self, alerts: List[Dict]) -> List[Dict]:
        """Remove duplicate alerts for same risk type and region"""
        unique_alerts = {}
        
        for alert in alerts:
            key = f"{alert['risk_type']}_{alert['region']}"
            
            if key not in unique_alerts or alert['timestamp'] > unique_alerts[key]['timestamp']:
                unique_alerts[key] = alert
        
        return list(unique_alerts.values())
    
    def get_active_alerts(self, filter_level: str = None, 
                         filter_type: str = None) -> List[Dict]:
        """Get currently active alerts with optional filtering"""
        filtered_alerts = self.active_alerts.copy()
        
        if filter_level:
            filtered_alerts = [a for a in filtered_alerts if a['alert_level'] == filter_level]
        
        if filter_type:
            filtered_alerts = [a for a in filtered_alerts if a['risk_type'] == filter_type]
        
        # Sort by risk value (highest first)
        filtered_alerts.sort(key=lambda x: x['risk_value'], reverse=True)
        
        return filtered_alerts
    
    def acknowledge_alert(self, alert_id: str, acknowledged_by: str = "System"):
        """Acknowledge an alert"""
        for alert in self.active_alerts:
            if alert['id'] == alert_id:
                alert['acknowledged'] = True
                alert['acknowledged_by'] = acknowledged_by
                alert['acknowledged_at'] = datetime.now()
                break
    
    def resolve_alert(self, alert_id: str, resolved_by: str = "System"):
        """Resolve an alert and move to history"""
        for i, alert in enumerate(self.active_alerts):
            if alert['id'] == alert_id:
                alert['status'] = 'resolved'
                alert['resolved_by'] = resolved_by
                alert['resolved_at'] = datetime.now()
                
                # Move to history
                self.alert_history.append(alert)
                self.active_alerts.pop(i)
                break
    
    def generate_alert_summary(self) -> Dict:
        """Generate summary statistics for alerts"""
        total_active = len(self.active_alerts)
        
        # Count by level
        level_counts = {}
        for level in ['critical', 'high', 'medium']:
            level_counts[level] = len([a for a in self.active_alerts if a['alert_level'] == level])
        
        # Count by type
        type_counts = {}
        for alert in self.active_alerts:
            risk_type = alert['risk_type']
            type_counts[risk_type] = type_counts.get(risk_type, 0) + 1
        
        # Recent activity (last 24 hours)
        recent_threshold = datetime.now() - timedelta(hours=24)
        recent_alerts = [a for a in self.active_alerts if a['timestamp'] > recent_threshold]
        
        return {
            'total_active': total_active,
            'critical_alerts': level_counts.get('critical', 0),
            'high_alerts': level_counts.get('high', 0),
            'medium_alerts': level_counts.get('medium', 0),
            'by_type': type_counts,
            'recent_24h': len(recent_alerts),
            'oldest_alert': min([a['timestamp'] for a in self.active_alerts]) if self.active_alerts else None,
            'newest_alert': max([a['timestamp'] for a in self.active_alerts]) if self.active_alerts else None
        }
    
    def create_notification_message(self, alert: Dict) -> str:
        """Create formatted notification message for an alert"""
        level_emoji = {
            'critical': '🚨',
            'high': '⚠️',
            'medium': '⚡'
        }
        
        type_emoji = {
            'flood': '🌊',
            'drought': '🏜️',
            'wildfire': '🔥',
            'hurricane': '🌀'
        }
        
        emoji = level_emoji.get(alert['alert_level'], '⚠️')
        type_icon = type_emoji.get(alert['risk_type'], '⚠️')
        
        message = f"""
{emoji} {alert['alert_level'].upper()} ALERT {emoji}

{type_icon} {alert['risk_type'].title()} Risk: {alert['risk_value']:.1f}%
📍 Region: {alert['region']}
🕐 Time: {alert['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}

🎯 IMMEDIATE ACTIONS:
"""
        
        for i, rec in enumerate(alert['recommendations'][:3], 1):
            message += f"{i}. {rec}\n"
        
        return message
    
    def export_alerts_report(self, start_date: datetime = None, 
                           end_date: datetime = None) -> pd.DataFrame:
        """Export alerts data as DataFrame for reporting"""
        all_alerts = self.active_alerts + self.alert_history
        
        if start_date:
            all_alerts = [a for a in all_alerts if a['timestamp'] >= start_date]
        
        if end_date:
            all_alerts = [a for a in all_alerts if a['timestamp'] <= end_date]
        
        if not all_alerts:
            return pd.DataFrame()
        
        # Convert to DataFrame
        df_alerts = pd.DataFrame(all_alerts)
        
        # Clean up for export
        export_columns = [
            'timestamp', 'region', 'risk_type', 'risk_value', 
            'alert_level', 'status'
        ]
        
        available_columns = [col for col in export_columns if col in df_alerts.columns]
        df_export = df_alerts[available_columns].copy()
        
        # Format timestamp
        if 'timestamp' in df_export.columns:
            df_export['timestamp'] = df_export['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        return df_export
    
    def calculate_alert_trends(self, days: int = 30) -> Dict:
        """Calculate alert trends over specified period"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Get alerts in period
        period_alerts = [a for a in self.alert_history 
                        if start_date <= a['timestamp'] <= end_date]
        
        # Daily counts
        daily_counts = {}
        for alert in period_alerts:
            date_key = alert['timestamp'].strftime('%Y-%m-%d')
            daily_counts[date_key] = daily_counts.get(date_key, 0) + 1
        
        # Type trends
        type_trends = {}
        for alert in period_alerts:
            risk_type = alert['risk_type']
            type_trends[risk_type] = type_trends.get(risk_type, 0) + 1
        
        # Level trends
        level_trends = {}
        for alert in period_alerts:
            level = alert['alert_level']
            level_trends[level] = level_trends.get(level, 0) + 1
        
        return {
            'period_days': days,
            'total_alerts': len(period_alerts),
            'daily_counts': daily_counts,
            'type_trends': type_trends,
            'level_trends': level_trends,
            'avg_daily': len(period_alerts) / days if days > 0 else 0
        }
    
    def set_custom_thresholds(self, risk_type: str, thresholds: Dict[str, float]):
        """Set custom alert thresholds for a risk type"""
        if risk_type in self.alert_thresholds:
            self.alert_thresholds[risk_type].update(thresholds)
            st.success(f"Updated thresholds for {risk_type}")
        else:
            st.error(f"Unknown risk type: {risk_type}")
    
    def get_recommendations_for_region(self, region: str, 
                                     risk_types: List[str] = None) -> Dict:
        """Get all active recommendations for a specific region"""
        region_alerts = [a for a in self.active_alerts if a['region'] == region]
        
        if risk_types:
            region_alerts = [a for a in region_alerts if a['risk_type'] in risk_types]
        
        recommendations_by_type = {}
        for alert in region_alerts:
            risk_type = alert['risk_type']
            if risk_type not in recommendations_by_type:
                recommendations_by_type[risk_type] = {
                    'level': alert['alert_level'],
                    'risk_value': alert['risk_value'],
                    'recommendations': alert['recommendations']
                }
            elif alert['risk_value'] > recommendations_by_type[risk_type]['risk_value']:
                # Use recommendations from higher risk alert
                recommendations_by_type[risk_type] = {
                    'level': alert['alert_level'],
                    'risk_value': alert['risk_value'],
                    'recommendations': alert['recommendations']
                }
        
        return recommendations_by_type
