"""Shared building blocks for the four retrieval models.

Only the pieces that should never have differed between models live here:
dataset construction and gender filtering, retrieval metrics, seeding, and
log formatting. Each model keeps its own architecture, audio preprocessing,
optimizer and precision -- those differences are the experiment.
"""
