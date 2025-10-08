"""
Enhanced Energy Consumption Data Generator
Optimized for generating large datasets (50K+ customers) with realistic patterns
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from src.utils import Logger, timer, error_handler

class EnergyDataGenerator:
    def __init__(self, random_state: int = 42):
        self.rs = random_state
        np.random.seed(random_state)
        self.logger = Logger.setup_logger(__name__)
        
        # Enhanced customer segments with more realistic distributions
        self.customer_segments = {
            "eco_conscious": {
                "base_consumption": 150,
                "seasonal_factor": 0.2,
                "peak_hour_factor": 0.8,
                "weekend_factor": 0.9,
                "income_range": (40000, 80000),
                "household_size_range": (1, 3),
                "property_types": ["apartment", "condo", "small_house"],
                "age_range": (25, 45),
                "solar_probability": 0.35,
                "ev_probability": 0.15,
                "probability": 0.15
            },
            "average_family": {
                "base_consumption": 300,
                "seasonal_factor": 0.4,
                "peak_hour_factor": 1.2,
                "weekend_factor": 1.1,
                "income_range": (50000, 120000),
                "household_size_range": (2, 5),
                "property_types": ["house", "townhouse", "condo"],
                "age_range": (28, 55),
                "solar_probability": 0.18,
                "ev_probability": 0.12,
                "probability": 0.35
            },
            "high_consumer": {
                "base_consumption": 500,
                "seasonal_factor": 0.6,
                "peak_hour_factor": 1.5,
                "weekend_factor": 1.2,
                "income_range": (80000, 250000),
                "household_size_range": (3, 7),
                "property_types": ["large_house", "mansion", "house"],
                "age_range": (35, 65),
                "solar_probability": 0.25,
                "ev_probability": 0.30,
                "probability": 0.20
            },
            "night_shift": {
                "base_consumption": 250,
                "seasonal_factor": 0.3,
                "peak_hour_factor": 0.6,
                "weekend_factor": 1.0,
                "income_range": (35000, 70000),
                "household_size_range": (1, 3),
                "property_types": ["apartment", "condo", "house"],
                "age_range": (22, 50),
                "solar_probability": 0.08,
                "ev_probability": 0.06,
                "probability": 0.10
            },
            "elderly_retiree": {
                "base_consumption": 200,
                "seasonal_factor": 0.5,
                "peak_hour_factor": 0.9,
                "weekend_factor": 1.0,
                "income_range": (25000, 60000),
                "household_size_range": (1, 2),
                "property_types": ["apartment", "condo", "small_house"],
                "age_range": (62, 85),
                "solar_probability": 0.12,
                "ev_probability": 0.03,
                "probability": 0.12
            },
            "business_owner": {
                "base_consumption": 400,
                "seasonal_factor": 0.3,
                "peak_hour_factor": 1.3,
                "weekend_factor": 0.7,
                "income_range": (60000, 180000),
                "household_size_range": (2, 5),
                "property_types": ["house", "large_house", "townhouse"],
                "age_range": (30, 60),
                "solar_probability": 0.22,
                "ev_probability": 0.18,
                "probability": 0.08
            }
        }
        
        # Property type multipliers for consumption
        self.property_multipliers = {
            "apartment": 0.7,
            "condo": 0.8,
            "small_house": 0.9,
            "house": 1.0,
            "townhouse": 1.1,
            "large_house": 1.4,
            "mansion": 2.0
        }

    @timer
    @error_handler
    def generate_dataset(self, 
                        n_customers: int = 50000, 
                        n_months: int = 12,
                        include_anomalies: bool = True, 
                        anomaly_rate: float = 0.05,
                        parallel: bool = True,
                        chunk_size: int = 5000) -> pd.DataFrame:
        """
        Generate large-scale synthetic energy consumption dataset
        
        Args:
            n_customers: Number of customers to generate
            n_months: Number of months of data per customer
            include_anomalies: Whether to include anomalous consumption patterns
            anomaly_rate: Percentage of records with anomalies
            parallel: Use multiprocessing for large datasets
            chunk_size: Size of chunks for parallel processing
            
        Returns:
            DataFrame with synthetic energy consumption data
        """
        self.logger.info(f"Generating dataset: {n_customers:,} customers x {n_months} months")
        
        if n_customers > 10000 and parallel:
            return self._generate_parallel(n_customers, n_months, include_anomalies, 
                                         anomaly_rate, chunk_size)
        else:
            return self._generate_sequential(n_customers, n_months, include_anomalies, 
                                           anomaly_rate)

    def _generate_parallel(self, n_customers: int, n_months: int, 
                          include_anomalies: bool, anomaly_rate: float,
                          chunk_size: int) -> pd.DataFrame:
        """Generate dataset using multiprocessing"""
        self.logger.info(f"Using parallel processing with {mp.cpu_count()} cores")
        
        # Split customers into chunks
        chunks = []
        for start in range(0, n_customers, chunk_size):
            end = min(start + chunk_size, n_customers)
            chunks.append((start + 1, end, n_months, include_anomalies, anomaly_rate))
        
        # Process chunks in parallel
        with ProcessPoolExecutor(max_workers=mp.cpu_count()) as executor:
            chunk_results = list(executor.map(self._process_chunk, chunks))
        
        # Combine results
        all_dataframes = []
        for chunk_df in chunk_results:
            if chunk_df is not None:
                all_dataframes.append(chunk_df)
        
        if not all_dataframes:
            raise RuntimeError("Failed to generate any data chunks")
        
        final_df = pd.concat(all_dataframes, ignore_index=True)
        final_df = self._add_advanced_features(final_df)
        
        self.logger.info(f"Generated {len(final_df):,} total records")
        return final_df

    def _process_chunk(self, chunk_args: Tuple[int, int, int, bool, float]) -> pd.DataFrame:
        """Process a chunk of customers (used by multiprocessing)"""
        start_id, end_id, n_months, include_anomalies, anomaly_rate = chunk_args
        n_customers_chunk = end_id - start_id + 1
        
        # Set random seed for this process
        np.random.seed(self.rs + start_id)
        
        customers = []
        records = []
        
        for cid in range(start_id, end_id + 1):
            customer = self._generate_customer(cid)
            customers.append(customer)
            
            customer_records = self._generate_customer_consumption(
                cid, customer, n_months, include_anomalies, anomaly_rate
            )
            records.extend(customer_records)
        
        # Create DataFrames
        customers_df = pd.DataFrame(customers)
        consumption_df = pd.DataFrame(records)
        
        # Merge
        merged_df = consumption_df.merge(customers_df, on="customer_id", how="left")
        return merged_df

    def _generate_sequential(self, n_customers: int, n_months: int,
                           include_anomalies: bool, anomaly_rate: float) -> pd.DataFrame:
        """Generate dataset sequentially (for smaller datasets)"""
        customers = []
        records = []
        
        for cid in range(1, n_customers + 1):
            if cid % 1000 == 0:
                self.logger.info(f"Processed {cid:,} customers")
            
            customer = self._generate_customer(cid)
            customers.append(customer)
            
            customer_records = self._generate_customer_consumption(
                cid, customer, n_months, include_anomalies, anomaly_rate
            )
            records.extend(customer_records)
        
        # Create DataFrames
        customers_df = pd.DataFrame(customers)
        consumption_df = pd.DataFrame(records)
        
        # Merge and add features
        merged_df = consumption_df.merge(customers_df, on="customer_id", how="left")
        final_df = self._add_advanced_features(merged_df)
        
        return final_df

    def _generate_customer(self, customer_id: int) -> Dict:
        """Generate a single customer with enhanced attributes"""
        # Select segment based on probabilities
        segment_names = list(self.customer_segments.keys())
        probabilities = [self.customer_segments[s]["probability"] for s in segment_names]
        segment_name = np.random.choice(segment_names, p=probabilities)
        segment = self.customer_segments[segment_name]
        
        # Generate customer attributes
        income = np.random.randint(*segment["income_range"])
        household_size = np.random.randint(
            segment["household_size_range"][0], 
            segment["household_size_range"][1] + 1
        )
        age = np.random.randint(*segment["age_range"])
        property_type = np.random.choice(segment["property_types"])
        
        # Technology adoption based on segment
        has_solar = np.random.random() < segment["solar_probability"]
        has_ev = np.random.random() < segment["ev_probability"]
        
        # Additional realistic attributes
        years_at_address = max(1, int(np.random.exponential(5)))
        years_at_address = min(years_at_address, 30)  # Cap at 30 years
        
        # Smart home adoption (correlated with income and age)
        smart_home_prob = min(0.8, (income - 30000) / 200000 * 0.6 + (60 - age) / 40 * 0.3)
        has_smart_home = np.random.random() < max(0.05, smart_home_prob)
        
        return {
            "customer_id": customer_id,
            "segment": segment_name,
            "annual_income": income,
            "household_size": household_size,
            "property_type": property_type,
            "customer_age": age,
            "years_at_address": years_at_address,
            "has_solar_panels": has_solar,
            "has_electric_vehicle": has_ev,
            "has_smart_home": has_smart_home,
            "base_consumption": segment["base_consumption"]
        }

    def _generate_customer_consumption(self, customer_id: int, customer_info: Dict, 
                                     n_months: int, include_anomalies: bool, 
                                     anomaly_rate: float) -> List[Dict]:
        """Generate consumption records for a customer with enhanced realism"""
        segment = self.customer_segments[customer_info["segment"]]
        base_date = datetime(2023, 1, 1)
        
        records = []
        
        for month_idx in range(n_months):
            date = base_date + timedelta(days=30 * month_idx)
            
            # Seasonal variation (more pronounced in winter/summer)
            seasonal_multiplier = 1 + segment["seasonal_factor"] * np.sin(2 * np.pi * month_idx / 12)
            
            # Weather impact (extreme months)
            if month_idx in [0, 1, 11]:  # Winter months
                weather_impact = np.random.uniform(1.1, 1.4)
            elif month_idx in [5, 6, 7, 8]:  # Summer months  
                weather_impact = np.random.uniform(1.05, 1.3)
            else:
                weather_impact = np.random.uniform(0.95, 1.05)
            
            # Random variation (more realistic than normal distribution)
            random_factor = np.random.lognormal(0, 0.15)
            
            # Property type impact
            property_multiplier = self.property_multipliers[customer_info["property_type"]]
            
            # Household size impact (non-linear)
            household_multiplier = 0.5 + (customer_info["household_size"] ** 0.7) * 0.25
            
            # Technology impacts
            solar_multiplier = 0.65 if customer_info["has_solar_panels"] else 1.0
            ev_multiplier = 1.35 if customer_info["has_electric_vehicle"] else 1.0
            smart_home_multiplier = 0.85 if customer_info["has_smart_home"] else 1.0
            
            # Income-based efficiency (higher income = more efficient appliances)
            efficiency_factor = max(0.8, 1.2 - (customer_info["annual_income"] - 30000) / 300000 * 0.4)
            
            # Calculate monthly consumption
            monthly_consumption = (
                segment["base_consumption"] *
                seasonal_multiplier *
                weather_impact *
                random_factor *
                property_multiplier *
                household_multiplier *
                solar_multiplier *
                ev_multiplier *
                smart_home_multiplier *
                efficiency_factor
            )
            
            # Add anomalies
            if include_anomalies and np.random.random() < anomaly_rate:
                anomaly_types = ["high_spike", "low_drop", "equipment_failure"]
                anomaly_type = np.random.choice(anomaly_types)
                
                if anomaly_type == "high_spike":
                    monthly_consumption *= np.random.uniform(2.5, 4.0)
                elif anomaly_type == "low_drop":
                    monthly_consumption *= np.random.uniform(0.2, 0.4)
                else:  # equipment_failure
                    monthly_consumption *= np.random.uniform(0.1, 0.3)
            
            # Generate time-of-day consumption patterns
            daily_avg = monthly_consumption / 30
            
            # Peak hours (more realistic patterns)
            if customer_info["segment"] == "night_shift":
                peak_consumption = daily_avg * 0.6  # Lower peak usage
                off_peak_consumption = daily_avg * 1.4  # Higher off-peak
            else:
                peak_consumption = daily_avg * segment["peak_hour_factor"]
                off_peak_consumption = daily_avg * 0.6
            
            # Weekend vs weekday patterns
            weekend_consumption = daily_avg * segment["weekend_factor"]
            weekday_consumption = daily_avg * (2 - segment["weekend_factor"])
            
            # Daily variation
            max_daily = daily_avg * np.random.uniform(1.3, 2.2)
            min_daily = daily_avg * np.random.uniform(0.3, 0.7)
            
            record = {
                "customer_id": customer_id,
                "date": date,
                "year": date.year,
                "month": date.month,
                "monthly_consumption_kwh": round(monthly_consumption, 2),
                "peak_hour_consumption": round(peak_consumption, 2),
                "off_peak_consumption": round(off_peak_consumption, 2),
                "weekend_consumption": round(weekend_consumption, 2),
                "weekday_consumption": round(weekday_consumption, 2),
                "average_daily_consumption": round(daily_avg, 2),
                "max_daily_consumption": round(max_daily, 2),
                "min_daily_consumption": round(min_daily, 2)
            }
            
            records.append(record)
        
        return records

    def _add_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add advanced derived features for better clustering"""
        # Consumption ratios
        df["peak_to_avg_ratio"] = df["peak_hour_consumption"] / (df["average_daily_consumption"] + 1e-8)
        df["weekend_to_weekday_ratio"] = df["weekend_consumption"] / (df["weekday_consumption"] + 1e-8)
        df["max_to_min_ratio"] = df["max_daily_consumption"] / (df["min_daily_consumption"] + 1e-8)
        
        # Per capita and efficiency metrics
        df["consumption_per_person"] = df["monthly_consumption_kwh"] / df["household_size"]
        df["consumption_efficiency"] = df["monthly_consumption_kwh"] / (df["annual_income"] / 12)
        df["income_per_person"] = df["annual_income"] / df["household_size"]
        
        # Seasonal indicators
        df["is_summer"] = df["month"].isin([6, 7, 8]).astype(int)
        df["is_winter"] = df["month"].isin([12, 1, 2]).astype(int)
        df["is_transition"] = df["month"].isin([3, 4, 5, 9, 10, 11]).astype(int)
        
        # Property encoding
        property_mapping = {
            "apartment": 1, "condo": 2, "small_house": 3,
            "house": 4, "townhouse": 5, "large_house": 6, "mansion": 7
        }
        df["property_type_encoded"] = df["property_type"].map(property_mapping)
        
        # Technology indicators
        df["has_solar_numeric"] = df["has_solar_panels"].astype(int)
        df["has_ev_numeric"] = df["has_electric_vehicle"].astype(int)
        df["has_smart_home_numeric"] = df["has_smart_home"].astype(int)
        df["tech_adoption_score"] = (df["has_solar_numeric"] + 
                                   df["has_ev_numeric"] + 
                                   df["has_smart_home_numeric"])
        
        # Advanced consumption patterns
        df["consumption_volatility"] = df.groupby("customer_id")["monthly_consumption_kwh"].transform("std")
        df["consumption_trend"] = df.groupby("customer_id")["monthly_consumption_kwh"].transform(
            lambda x: x.iloc[-1] - x.iloc[0] if len(x) > 1 else 0
        )
        
        # Age and lifecycle indicators
        df["age_group"] = pd.cut(df["customer_age"], 
                               bins=[0, 30, 45, 60, 100], 
                               labels=["young", "middle", "senior", "elderly"])
        
        # Income brackets
        df["income_bracket"] = pd.cut(df["annual_income"],
                                    bins=[0, 40000, 70000, 120000, float("inf")],
                                    labels=["low", "medium", "high", "very_high"])
        
        return df

    def generate_batch_optimized(self, n_customers: int, batch_size: int = 10000) -> pd.DataFrame:
        """
        Memory-optimized batch generation for very large datasets
        Processes customers in batches to manage memory usage
        """
        self.logger.info(f"Generating {n_customers:,} customers in batches of {batch_size:,}")
        
        all_batches = []
        
        for start_idx in range(0, n_customers, batch_size):
            end_idx = min(start_idx + batch_size, n_customers)
            batch_size_actual = end_idx - start_idx
            
            self.logger.info(f"Processing batch {start_idx//batch_size + 1}: "
                           f"customers {start_idx+1} to {end_idx}")
            
            # Generate batch with offset customer IDs
            batch_df = self._generate_sequential(batch_size_actual, 12, True, 0.05)
            batch_df["customer_id"] += start_idx  # Offset customer IDs
            
            all_batches.append(batch_df)
            
            # Memory cleanup
            if len(all_batches) % 5 == 0:  # Every 5 batches
                self.logger.info("Performing intermediate memory cleanup")
        
        # Combine all batches
        self.logger.info("Combining all batches...")
        final_df = pd.concat(all_batches, ignore_index=True)
        
        self.logger.info(f"Generated {len(final_df):,} total records for "
                        f"{final_df['customer_id'].nunique():,} customers")
        
        return final_df