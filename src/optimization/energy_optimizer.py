"""
Energy Distribution Optimization Module

This module implements optimization algorithms for energy distribution,
including linear programming, genetic algorithms, and reinforcement learning
approaches.
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize, linprog
import pulp
from typing import Dict, List, Tuple, Any, Optional
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnergyOptimizer:
    """Energy distribution optimization using various algorithms."""
    
    def __init__(self, optimization_dir: str = "./models"):
        """Initialize the energy optimizer.
        
        Args:
            optimization_dir: Directory to save optimization results
        """
        self.optimization_dir = Path(optimization_dir)
        self.optimization_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
        
    def linear_programming_optimization(self, 
                                      demand_forecast: List[float],
                                      energy_sources: Dict[str, Dict],
                                      constraints: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize energy distribution using linear programming.
        
        Args:
            demand_forecast: Forecasted energy demand for each time period
            energy_sources: Dictionary of available energy sources with costs and capacities
            constraints: Additional constraints for optimization
            
        Returns:
            Optimization results
        """
        logger.info("Running linear programming optimization...")
        
        n_periods = len(demand_forecast)
        n_sources = len(energy_sources)
        source_names = list(energy_sources.keys())
        
        # Create the problem
        prob = pulp.LpProblem("Energy_Distribution", pulp.LpMinimize)
        
        # Decision variables: energy allocated from each source at each time period
        energy_vars = {}
        for t in range(n_periods):
            for s, source in enumerate(source_names):
                var_name = f"energy_{source}_{t}"
                energy_vars[var_name] = pulp.LpVariable(
                    var_name, lowBound=0, upBound=energy_sources[source]['capacity']
                )
        
        # Objective function: minimize total cost
        total_cost = 0
        for t in range(n_periods):
            for s, source in enumerate(source_names):
                var_name = f"energy_{source}_{t}"
                cost = energy_sources[source]['cost_per_mwh']
                total_cost += cost * energy_vars[var_name]
        
        prob += total_cost
        
        # Constraints
        # 1. Meet demand at each time period
        for t in range(n_periods):
            total_supply = 0
            for source in source_names:
                var_name = f"energy_{source}_{t}"
                total_supply += energy_vars[var_name]
            prob += total_supply >= demand_forecast[t], f"Demand_constraint_{t}"
        
        # 2. Source capacity constraints (already handled in variable bounds)
        
        # 3. Additional constraints
        if 'renewable_minimum' in constraints:
            renewable_sources = constraints.get('renewable_sources', [])
            for t in range(n_periods):
                renewable_supply = 0
                total_supply = 0
                for source in source_names:
                    var_name = f"energy_{source}_{t}"
                    total_supply += energy_vars[var_name]
                    if source in renewable_sources:
                        renewable_supply += energy_vars[var_name]
                
                min_renewable = constraints['renewable_minimum'] * total_supply
                prob += renewable_supply >= min_renewable, f"Renewable_constraint_{t}"
        
        # Solve the problem
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        # Extract results
        if prob.status == pulp.LpStatusOptimal:
            optimal_allocation = {}
            total_cost_value = 0
            
            for t in range(n_periods):
                period_allocation = {}
                period_cost = 0
                
                for source in source_names:
                    var_name = f"energy_{source}_{t}"
                    allocation = energy_vars[var_name].varValue or 0
                    period_allocation[source] = allocation
                    period_cost += allocation * energy_sources[source]['cost_per_mwh']
                
                optimal_allocation[f"period_{t}"] = period_allocation
                total_cost_value += period_cost
            
            results = {
                'status': 'optimal',
                'total_cost': total_cost_value,
                'allocation': optimal_allocation,
                'objective_value': pulp.value(prob.objective),
                'demand_met': all(
                    sum(optimal_allocation[f"period_{t}"].values()) >= demand_forecast[t]
                    for t in range(n_periods)
                )
            }
            
            logger.info(f"Optimization successful. Total cost: ${total_cost_value:,.2f}")
            
        else:
            results = {
                'status': 'infeasible',
                'message': 'No feasible solution found'
            }
            logger.warning("Optimization failed - no feasible solution")
        
        return results
    
    def genetic_algorithm_optimization(self,
                                     demand_forecast: List[float],
                                     energy_sources: Dict[str, Dict],
                                     constraints: Dict[str, Any],
                                     population_size: int = 100,
                                     generations: int = 50) -> Dict[str, Any]:
        """Optimize energy distribution using genetic algorithm.
        
        Args:
            demand_forecast: Forecasted energy demand
            energy_sources: Available energy sources
            constraints: Optimization constraints
            population_size: Size of GA population
            generations: Number of generations
            
        Returns:
            Optimization results
        """
        logger.info("Running genetic algorithm optimization...")
        
        n_periods = len(demand_forecast)
        n_sources = len(energy_sources)
        source_names = list(energy_sources.keys())
        
        def fitness_function(individual):
            """Calculate fitness (negative cost) for an individual."""
            allocation = individual.reshape(n_periods, n_sources)
            
            # Check constraints
            total_cost = 0
            penalty = 0
            
            for t in range(n_periods):
                period_supply = 0
                period_cost = 0
                
                for s, source in enumerate(source_names):
                    supply = allocation[t, s]
                    capacity = energy_sources[source]['capacity']
                    cost = energy_sources[source]['cost_per_mwh']
                    
                    # Capacity constraint penalty
                    if supply > capacity:
                        penalty += 1000 * (supply - capacity)
                    
                    period_supply += supply
                    period_cost += supply * cost
                
                # Demand constraint penalty
                if period_supply < demand_forecast[t]:
                    penalty += 1000 * (demand_forecast[t] - period_supply)
                
                total_cost += period_cost
            
            # Return negative cost minus penalties (maximize fitness)
            return -(total_cost + penalty)
        
        def generate_individual():
            """Generate a random individual (allocation matrix)."""
            individual = []
            for t in range(n_periods):
                remaining_demand = demand_forecast[t]
                period_allocation = []
                
                for s, source in enumerate(source_names):
                    capacity = energy_sources[source]['capacity']
                    max_allocation = min(capacity, remaining_demand)
                    allocation = np.random.uniform(0, max_allocation)
                    period_allocation.append(allocation)
                    remaining_demand = max(0, remaining_demand - allocation)
                
                individual.extend(period_allocation)
            
            return np.array(individual)
        
        def crossover(parent1, parent2):
            """Single point crossover."""
            crossover_point = np.random.randint(1, len(parent1))
            child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
            return child1, child2
        
        def mutate(individual, mutation_rate=0.1):
            """Random mutation."""
            mutated = individual.copy()
            for i in range(len(individual)):
                if np.random.random() < mutation_rate:
                    # Add small random change
                    mutated[i] += np.random.normal(0, mutated[i] * 0.1)
                    mutated[i] = max(0, mutated[i])  # Ensure non-negative
            return mutated
        
        # Initialize population
        population = [generate_individual() for _ in range(population_size)]
        
        best_fitness = float('-inf')
        best_individual = None
        
        # Evolution loop
        for generation in range(generations):
            # Evaluate fitness
            fitness_scores = [fitness_function(ind) for ind in population]
            
            # Track best individual
            gen_best_idx = np.argmax(fitness_scores)
            if fitness_scores[gen_best_idx] > best_fitness:
                best_fitness = fitness_scores[gen_best_idx]
                best_individual = population[gen_best_idx].copy()
            
            # Selection (tournament)
            new_population = []
            for _ in range(population_size // 2):
                # Tournament selection
                tournament_size = 5
                tournament_indices = np.random.choice(population_size, tournament_size, replace=False)
                tournament_fitness = [fitness_scores[i] for i in tournament_indices]
                winner1_idx = tournament_indices[np.argmax(tournament_fitness)]
                
                tournament_indices = np.random.choice(population_size, tournament_size, replace=False)
                tournament_fitness = [fitness_scores[i] for i in tournament_indices]
                winner2_idx = tournament_indices[np.argmax(tournament_fitness)]
                
                # Crossover
                parent1 = population[winner1_idx]
                parent2 = population[winner2_idx]
                child1, child2 = crossover(parent1, parent2)
                
                # Mutation
                child1 = mutate(child1)
                child2 = mutate(child2)
                
                new_population.extend([child1, child2])
            
            population = new_population
        
        # Extract best solution
        if best_individual is not None:
            allocation_matrix = best_individual.reshape(n_periods, n_sources)
            
            optimal_allocation = {}
            total_cost = 0
            
            for t in range(n_periods):
                period_allocation = {}
                for s, source in enumerate(source_names):
                    allocation = allocation_matrix[t, s]
                    period_allocation[source] = allocation
                    total_cost += allocation * energy_sources[source]['cost_per_mwh']
                
                optimal_allocation[f"period_{t}"] = period_allocation
            
            results = {
                'status': 'optimal',
                'total_cost': total_cost,
                'allocation': optimal_allocation,
                'best_fitness': best_fitness,
                'generations_run': generations
            }
            
            logger.info(f"GA optimization completed. Total cost: ${total_cost:,.2f}")
        else:
            results = {
                'status': 'failed',
                'message': 'Genetic algorithm failed to find solution'
            }
        
        return results
    
    def reinforcement_learning_optimization(self,
                                          demand_forecast: List[float],
                                          energy_sources: Dict[str, Dict],
                                          constraints: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize using a simplified RL approach (Q-learning-inspired).
        
        Args:
            demand_forecast: Forecasted energy demand
            energy_sources: Available energy sources
            constraints: Optimization constraints
            
        Returns:
            Optimization results
        """
        logger.info("Running reinforcement learning optimization...")
        
        # This is a simplified RL approach for demonstration
        # In practice, you would use more sophisticated RL libraries like stable-baselines3
        
        n_periods = len(demand_forecast)
        source_names = list(energy_sources.keys())
        
        # State: remaining demand, time period
        # Action: allocation percentages for each source
        # Reward: negative cost + penalty for unmet demand
        
        def get_reward(allocation, period_demand, period_idx):
            """Calculate reward for a given allocation."""
            total_supply = sum(allocation.values())
            total_cost = sum(
                allocation[source] * energy_sources[source]['cost_per_mwh']
                for source in source_names
            )
            
            # Penalty for unmet demand
            demand_penalty = max(0, period_demand - total_supply) * 1000
            
            # Penalty for over-capacity
            capacity_penalty = sum(
                max(0, allocation[source] - energy_sources[source]['capacity']) * 1000
                for source in source_names
            )
            
            return -(total_cost + demand_penalty + capacity_penalty)
        
        # Simple greedy strategy with randomization
        best_allocation = {}
        total_cost = 0
        
        for t, demand in enumerate(demand_forecast):
            period_allocation = {}
            remaining_demand = demand
            
            # Sort sources by cost efficiency
            sources_by_cost = sorted(
                source_names,
                key=lambda x: energy_sources[x]['cost_per_mwh']
            )
            
            # Allocate greedily with some randomization
            for source in sources_by_cost:
                capacity = energy_sources[source]['capacity']
                
                # Use up to 90% of remaining demand or capacity, whichever is smaller
                max_allocation = min(capacity, remaining_demand * 0.9)
                
                # Add some randomization
                allocation = max_allocation * np.random.uniform(0.8, 1.0)
                allocation = min(allocation, remaining_demand, capacity)
                
                period_allocation[source] = allocation
                remaining_demand -= allocation
                total_cost += allocation * energy_sources[source]['cost_per_mwh']
                
                if remaining_demand <= 0:
                    break
            
            # If demand not fully met, allocate remaining to cheapest available source
            if remaining_demand > 0:
                for source in sources_by_cost:
                    capacity = energy_sources[source]['capacity']
                    current_allocation = period_allocation.get(source, 0)
                    available_capacity = capacity - current_allocation
                    
                    if available_capacity > 0:
                        additional_allocation = min(remaining_demand, available_capacity)
                        period_allocation[source] = current_allocation + additional_allocation
                        remaining_demand -= additional_allocation
                        total_cost += additional_allocation * energy_sources[source]['cost_per_mwh']
                        
                        if remaining_demand <= 0:
                            break
            
            best_allocation[f"period_{t}"] = period_allocation
        
        results = {
            'status': 'optimal',
            'total_cost': total_cost,
            'allocation': best_allocation,
            'algorithm': 'simplified_rl'
        }
        
        logger.info(f"RL optimization completed. Total cost: ${total_cost:,.2f}")
        
        return results
    
    def compare_optimization_methods(self,
                                   demand_forecast: List[float],
                                   energy_sources: Dict[str, Dict],
                                   constraints: Dict[str, Any]) -> Dict[str, Any]:
        """Compare different optimization methods.
        
        Args:
            demand_forecast: Forecasted energy demand
            energy_sources: Available energy sources
            constraints: Optimization constraints
            
        Returns:
            Comparison results
        """
        logger.info("Comparing optimization methods...")
        
        methods = {
            'Linear Programming': self.linear_programming_optimization,
            'Genetic Algorithm': self.genetic_algorithm_optimization,
            'Reinforcement Learning': self.reinforcement_learning_optimization
        }
        
        comparison_results = {}
        
        for method_name, method_func in methods.items():
            try:
                if method_name == 'Genetic Algorithm':
                    result = method_func(
                        demand_forecast, energy_sources, constraints,
                        population_size=50, generations=25  # Reduced for faster execution
                    )
                else:
                    result = method_func(demand_forecast, energy_sources, constraints)
                
                comparison_results[method_name] = result
                
            except Exception as e:
                logger.error(f"Error in {method_name}: {e}")
                comparison_results[method_name] = {
                    'status': 'error',
                    'message': str(e)
                }
        
        # Create summary
        summary = {
            'best_method': None,
            'best_cost': float('inf'),
            'methods_comparison': []
        }
        
        for method, result in comparison_results.items():
            if result.get('status') == 'optimal' and 'total_cost' in result:
                cost = result['total_cost']
                summary['methods_comparison'].append({
                    'method': method,
                    'cost': cost,
                    'status': result['status']
                })
                
                if cost < summary['best_cost']:
                    summary['best_cost'] = cost
                    summary['best_method'] = method
        
        # Sort by cost
        summary['methods_comparison'].sort(key=lambda x: x['cost'])
        
        return {
            'individual_results': comparison_results,
            'summary': summary
        }
    
    def optimize_for_carbon_footprint(self,
                                    demand_forecast: List[float],
                                    energy_sources: Dict[str, Dict],
                                    carbon_limit: float) -> Dict[str, Any]:
        """Optimize for minimum cost while respecting carbon footprint limit.
        
        Args:
            demand_forecast: Forecasted energy demand
            energy_sources: Available energy sources (must include carbon_intensity)
            carbon_limit: Maximum allowed carbon emissions
            
        Returns:
            Optimization results
        """
        logger.info("Running carbon-constrained optimization...")
        
        n_periods = len(demand_forecast)
        source_names = list(energy_sources.keys())
        
        # Create the problem
        prob = pulp.LpProblem("Carbon_Constrained_Energy", pulp.LpMinimize)
        
        # Decision variables
        energy_vars = {}
        for t in range(n_periods):
            for source in source_names:
                var_name = f"energy_{source}_{t}"
                energy_vars[var_name] = pulp.LpVariable(
                    var_name, lowBound=0, upBound=energy_sources[source]['capacity']
                )
        
        # Objective: minimize cost
        total_cost = 0
        for t in range(n_periods):
            for source in source_names:
                var_name = f"energy_{source}_{t}"
                cost = energy_sources[source]['cost_per_mwh']
                total_cost += cost * energy_vars[var_name]
        
        prob += total_cost
        
        # Constraints
        # 1. Meet demand
        for t in range(n_periods):
            total_supply = sum(energy_vars[f"energy_{source}_{t}"] for source in source_names)
            prob += total_supply >= demand_forecast[t], f"Demand_{t}"
        
        # 2. Carbon constraint
        total_carbon = 0
        for t in range(n_periods):
            for source in source_names:
                var_name = f"energy_{source}_{t}"
                carbon_intensity = energy_sources[source].get('carbon_intensity', 0)
                total_carbon += energy_vars[var_name] * carbon_intensity
        
        prob += total_carbon <= carbon_limit, "Carbon_limit"
        
        # Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        if prob.status == pulp.LpStatusOptimal:
            optimal_allocation = {}
            total_cost_value = 0
            total_carbon_emissions = 0
            
            for t in range(n_periods):
                period_allocation = {}
                for source in source_names:
                    var_name = f"energy_{source}_{t}"
                    allocation = energy_vars[var_name].varValue or 0
                    period_allocation[source] = allocation
                    total_cost_value += allocation * energy_sources[source]['cost_per_mwh']
                    total_carbon_emissions += allocation * energy_sources[source].get('carbon_intensity', 0)
                
                optimal_allocation[f"period_{t}"] = period_allocation
            
            results = {
                'status': 'optimal',
                'total_cost': total_cost_value,
                'total_carbon_emissions': total_carbon_emissions,
                'carbon_limit': carbon_limit,
                'allocation': optimal_allocation
            }
            
            logger.info(f"Carbon-constrained optimization successful. "
                       f"Cost: ${total_cost_value:,.2f}, "
                       f"Carbon: {total_carbon_emissions:.2f} kg CO2")
        else:
            results = {
                'status': 'infeasible',
                'message': 'No feasible solution within carbon limit'
            }
        
        return results

def main():
    """Main function for optimization demonstration."""
    logger.info("Starting energy optimization demonstration...")
    
    # Sample data for demonstration
    demand_forecast = [100, 120, 80, 90, 110, 130, 95, 85]  # MWh for 8 time periods
    
    energy_sources = {
        'coal': {
            'capacity': 50,
            'cost_per_mwh': 30,
            'carbon_intensity': 1.0  # kg CO2 per MWh
        },
        'natural_gas': {
            'capacity': 80,
            'cost_per_mwh': 45,
            'carbon_intensity': 0.6
        },
        'solar': {
            'capacity': 40,
            'cost_per_mwh': 25,
            'carbon_intensity': 0.05
        },
        'wind': {
            'capacity': 60,
            'cost_per_mwh': 28,
            'carbon_intensity': 0.02
        },
        'hydro': {
            'capacity': 35,
            'cost_per_mwh': 20,
            'carbon_intensity': 0.01
        }
    }
    
    constraints = {
        'renewable_minimum': 0.3,  # 30% renewable
        'renewable_sources': ['solar', 'wind', 'hydro']
    }
    
    # Initialize optimizer
    optimizer = EnergyOptimizer()
    
    # Compare optimization methods
    comparison = optimizer.compare_optimization_methods(
        demand_forecast, energy_sources, constraints
    )
    
    # Print results
    print("\n" + "="*60)
    print("ENERGY OPTIMIZATION COMPARISON")
    print("="*60)
    
    if comparison['summary']['best_method']:
        print(f"Best Method: {comparison['summary']['best_method']}")
        print(f"Best Cost: ${comparison['summary']['best_cost']:,.2f}")
    
    print("\nMethod Comparison:")
    for method_result in comparison['summary']['methods_comparison']:
        print(f"  {method_result['method']}: ${method_result['cost']:,.2f}")
    
    # Carbon-constrained optimization
    print("\n" + "-"*40)
    print("CARBON-CONSTRAINED OPTIMIZATION")
    print("-"*40)
    
    carbon_result = optimizer.optimize_for_carbon_footprint(
        demand_forecast, energy_sources, carbon_limit=500
    )
    
    if carbon_result['status'] == 'optimal':
        print(f"Cost with carbon constraint: ${carbon_result['total_cost']:,.2f}")
        print(f"Total carbon emissions: {carbon_result['total_carbon_emissions']:.2f} kg CO2")
    else:
        print("Carbon-constrained optimization failed")
    
    logger.info("Energy optimization demonstration completed!")

if __name__ == "__main__":
    main()