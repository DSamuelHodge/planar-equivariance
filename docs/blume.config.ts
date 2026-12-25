import { defineConfig } from "blume";

const repoBase = process.env.GITHUB_REPOSITORY
  ? `/${process.env.GITHUB_REPOSITORY.split("/")[1]}`
  : "";

export default defineConfig({
  title: "planar-equivariance",
  description:
    "Matrix-free Cartesian equivariant tensor engine for O(n), SO(n), Sp(n), S_n and differentiable U_q(sl_2) symmetry discovery in PyTorch.",
  content: {
    root: ".",
  },
  deployment: {
    base: repoBase,
    site: "https://dsamuelhodge.github.io",
  },
});
