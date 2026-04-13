# JAX / Flax / Optax MNIST Migration

A clean implementation of an MNIST classifier using JAX, Flax, and Optax, demonstrating TensorFlow-to-JAX migration patterns and functional training loops.

---

## 🚀 Overview

This project showcases how to build and train a neural network in JAX using:

- Flax for model definition
- Optax for optimization
- JAX for functional transformations and JIT compilation

It reflects the shift from TensorFlow-style workflows to a **functional, explicit training paradigm**.

---

## 🧠 Key Concepts Demonstrated

- Functional training loop (no `.fit()`)
- Explicit parameter handling
- JIT-compiled training and evaluation steps
- Gradient computation with `jax.value_and_grad`
- Separation of model, optimizer, and training state

---

## ⚙️ Project Structure

