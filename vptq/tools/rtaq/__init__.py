# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RTAQ (Reasoning Termination-Aware Quantization) tooling for DeepSeek-V4.

Adapted from arXiv:2611.37751 to the DSV4 VPTQ-W2 + MXFP4-fallback
pipeline. See /mnt/share/w00608002/work/VPTQ/RTAQ流程设计.md.

Pipeline stages (each an idempotent CLI, watchdog-friendly):
  closing_capture  — teacher-forced router capture at closing positions
                     (the token position that predicts </think>) on AIME
                     outputs, over all MoE layers.
  analyze_knee     — per-(layer, expert) activation rate rho, descending
                     knee-point selection (replaces the paper's fixed
                     tau=0.8 threshold), plot archive.
  emit_fallback    — knee-above experts -> fallback_list.json (MXFP4
                     full/down_only) for quantize/export_vq2a8.py.
"""
