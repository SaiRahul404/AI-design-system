# Incident Report INC-0412 (Restricted)

Classification: Restricted. Security team only.

## Summary

On 9 March 2026 an attacker used a credential stuffing attack against the Northwind employee portal. 37 accounts were accessed with passwords leaked from unrelated third-party breaches.

## Root Cause

The affected employees had reused personal passwords for their Northwind accounts, and MFA was optional at the time.

## Remediation

All 37 accounts were locked and their passwords reset within four hours. MFA was enforced for every account on 14 March 2026. Aisha Khan led the response.
