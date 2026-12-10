#!/usr/bin/env node
/**
 * Example external Ising solver for `quip-solver-exec`.
 *
 * Implements the `quip-solver-exec` JSON contract:
 * - Reads `{h, j, edges, num_reads, num_sweeps, sweeps_per_beta, beta_range, seed}`
 *   from a file path argument or from stdin (`--stdin`).
 * - Runs deterministic simulated annealing over the spin configuration.
 * - Prints a JSON array of `{spins, energy_milli}` objects to stdout.
 *
 * Usage:
 *   quip-solver-exec --solver-cmd "node crates/quip-solver-exec/examples/greedy-ising.mjs {model}"
 *   quip-solver-exec --solver-stdin --solver-cmd "node crates/quip-solver-exec/examples/greedy-ising.mjs --stdin"
 */

import fs from "node:fs";

function makeRng(seed) {
  let state = (Number(seed) >>> 0) || 0x9e3779b9;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildAdjacency(numNodes, edges, j) {
  const adj = Array.from({ length: numNodes }, () => []);
  for (let e = 0; e < edges.length; e += 1) {
    const [u, v] = edges[e];
    const weight = j[e];
    if (u === v) {
      continue;
    }
    adj[u].push([v, weight]);
    adj[v].push([u, weight]);
  }
  return adj;
}

function computeEnergy(spins, h, j, edges) {
  let energy = 0;
  for (let i = 0; i < h.length; i += 1) {
    energy += h[i] * spins[i];
  }
  for (let e = 0; e < edges.length; e += 1) {
    const [u, v] = edges[e];
    energy += j[e] * spins[u] * spins[v];
  }
  return energy;
}

function sampleOneRead(model, adj, readIndex) {
  const n = model.h.length;
  const rng = makeRng((Number(model.seed || 0) + Math.imul(readIndex + 1, 0x9e3779b1)) >>> 0);
  const spins = new Int8Array(n);
  for (let i = 0; i < n; i += 1) {
    spins[i] = rng() < 0.5 ? -1 : 1;
  }

  const numSweeps = Math.max(0, Number(model.num_sweeps || 0));
  const sweepsPerBeta = Math.max(1, Number(model.sweeps_per_beta || 1));
  const [betaMin, betaMax] = Array.isArray(model.beta_range) && model.beta_range.length === 2
    ? [Number(model.beta_range[0]), Number(model.beta_range[1])]
    : [0.1, 3.0];

  let bestSpins = Int8Array.from(spins);
  let currentEnergy = computeEnergy(spins, model.h, model.j, model.edges);
  let bestEnergy = currentEnergy;

  if (n > 0 && numSweeps > 0) {
    const steps = Math.max(1, Math.ceil(numSweeps / sweepsPerBeta));
    for (let sweep = 0; sweep < numSweeps; sweep += 1) {
      const stepIdx = Math.floor(sweep / sweepsPerBeta);
      const frac = steps > 1 ? stepIdx / (steps - 1) : 1;
      const beta = betaMin + (betaMax - betaMin) * frac;

      for (let i = 0; i < n; i += 1) {
        let localField = model.h[i];
        const neighbors = adj[i];
        for (let k = 0; k < neighbors.length; k += 1) {
          const [nbr, weight] = neighbors[k];
          localField += weight * spins[nbr];
        }
        const deltaE = -2 * spins[i] * localField;
        if (deltaE <= 0 || rng() < Math.exp(-beta * deltaE)) {
          spins[i] = -spins[i];
          currentEnergy += deltaE;
          if (currentEnergy < bestEnergy) {
            bestEnergy = currentEnergy;
            bestSpins = Int8Array.from(spins);
          }
        }
      }
    }
  }

  const exactEnergy = computeEnergy(bestSpins, model.h, model.j, model.edges);
  return {
    spins: Array.from(bestSpins),
    energy_milli: Math.round(exactEnergy * 1000)
  };
}

function readModelInput() {
  const args = process.argv.slice(2);
  if (args.length === 0 || args[0] === "--stdin") {
    return fs.readFileSync(0, "utf8");
  }
  return fs.readFileSync(args[0], "utf8");
}

function main() {
  const raw = readModelInput();
  const model = JSON.parse(raw);
  const h = Array.isArray(model.h) ? model.h : [];
  const j = Array.isArray(model.j) ? model.j : [];
  const edges = Array.isArray(model.edges) ? model.edges : [];
  const numReads = Math.max(0, Number(model.num_reads || 0));

  const normalized = { ...model, h, j, edges };
  const adj = buildAdjacency(h.length, edges, j);
  const solutions = [];
  for (let r = 0; r < numReads; r += 1) {
    solutions.push(sampleOneRead(normalized, adj, r));
  }
  process.stdout.write(JSON.stringify(solutions) + "\n");
}

main();
