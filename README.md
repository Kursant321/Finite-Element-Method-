# 1D Finite Element Method Solver

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/Stack-NumPy%20|%20Matplotlib-orange)

A direct implementation of the Finite Element Method (FEM) for solving 1D differential equations with mixed boundary conditions.

## 🧮 Mathematical Problem

The script solves the following boundary value problem using numerical discretization:

$$-(k(x)u'(x))' = f(x) \quad \text{for } x \in (0, 2)$$

Where:
* $k(x)$ is a piecewise continuous diffusion coefficient.
* $f(x)$ is the source term ($100x^2$).
* Boundary conditions include **Robin** (left) and **Dirichlet** (right).

## 🛠️ Implementation Details

Unlike standard black-box solvers, this project implements the core FEM algorithm from scratch:
* **Basis Functions:** Linear Lagrange shape functions ($P_1$ elements).
* **Integration:** 2-point Gauss-Legendre quadrature for numerical exactness.
* **Matrix Assembly:** Manual construction of the stiffness matrix ($B$) and load vector ($L$).
* **Lifting Technique:** Handling non-homogeneous Dirichlet boundary conditions by shifting the solution space.

## 🚀 Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
