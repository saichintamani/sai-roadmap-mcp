#!/usr/bin/env node
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { readFileSync } from "fs";
import { fileURLToPath } from "url";
import { dirname, join } from "path";
import { spawn } from "child_process";

const __dirname = dirname(fileURLToPath(import.meta.url));
const data = JSON.parse(readFileSync(join(__dirname, "data.json"), "utf-8"));
const QUERY_SCRIPT = join(__dirname, "ml", "query.py");

const server = new McpServer({
  name: "sai-roadmap-mcp",
  version: "1.0.0",
});

/**
 * Runs the trained LSA semantic search model (Python/NumPy) as a
 * subprocess and parses its JSON output. The embedding model itself
 * (TF-IDF + truncated SVD) is implemented from scratch in
 * src/ml/lsa.py -- this just shells out to query it.
 */
function runSemanticSearch(query, topN) {
  return new Promise((resolve, reject) => {
    const proc = spawn("python3", [QUERY_SCRIPT, query, String(topN)]);
    let stdout = "";
    let stderr = "";

    proc.stdout.on("data", (chunk) => (stdout += chunk));
    proc.stderr.on("data", (chunk) => (stderr += chunk));

    proc.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(`query.py exited with code ${code}: ${stderr}`));
        return;
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (err) {
        reject(new Error(`Failed to parse model output: ${err.message}`));
      }
    });

    proc.on("error", (err) => reject(err));
  });
}


// Tool 1: Get profile + certifications, optionally filtered by skill keyword
server.registerTool(
  "get_certifications",
  {
    title: "Get Certifications",
    description:
      "Returns Sai Chintamani's certifications. Optionally filter by a skill keyword (e.g. 'Python', 'AI', 'SQL').",
    inputSchema: {
      skill: z
        .string()
        .optional()
        .describe("Optional skill keyword to filter certifications by"),
    },
  },
  async ({ skill }) => {
    let certs = data.certifications;
    if (skill) {
      const q = skill.toLowerCase();
      certs = certs.filter((c) =>
        c.skills.some((s) => s.toLowerCase().includes(q)) ||
        c.name.toLowerCase().includes(q)
      );
    }
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify({ count: certs.length, certifications: certs }, null, 2),
        },
      ],
    };
  }
);

// Tool 2: Get project list, optionally filtered by tech stack
server.registerTool(
  "get_projects",
  {
    title: "Get Projects",
    description:
      "Returns Sai Chintamani's portfolio projects. Optionally filter by a technology in the stack (e.g. 'React', 'FastAPI').",
    inputSchema: {
      tech: z
        .string()
        .optional()
        .describe("Optional technology keyword to filter projects by"),
    },
  },
  async ({ tech }) => {
    let projects = data.projects;
    if (tech) {
      const q = tech.toLowerCase();
      projects = projects.filter((p) =>
        p.stack.some((s) => s.toLowerCase().includes(q))
      );
    }
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify({ count: projects.length, projects }, null, 2),
        },
      ],
    };
  }
);

// Tool 3: Get the learning roadmap, optionally for a specific quarter
server.registerTool(
  "get_roadmap",
  {
    title: "Get Learning Roadmap",
    description:
      "Returns Sai Chintamani's 2026 AI engineering learning roadmap. Optionally filter to a specific quarter (Q1, Q2, Q3, or Q4).",
    inputSchema: {
      quarter: z
        .enum(["Q1", "Q2", "Q3", "Q4"])
        .optional()
        .describe("Optional quarter to filter the roadmap to"),
    },
  },
  async ({ quarter }) => {
    let quarters = data.roadmap.quarters;
    if (quarter) {
      quarters = quarters.filter((q) => q.period === quarter);
    }
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(
            { title: data.roadmap.title, quarters },
            null,
            2
          ),
        },
      ],
    };
  }
);

// Tool 4: Get basic profile info
server.registerTool(
  "get_profile",
  {
    title: "Get Profile",
    description: "Returns Sai Chintamani's basic profile information.",
    inputSchema: {},
  },
  async () => {
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(data.profile, null, 2),
        },
      ],
    };
  }
);

// Tool 5: Semantic search powered by a from-scratch TF-IDF + truncated
// SVD (Latent Semantic Analysis) embedding model, trained on the
// portfolio corpus. See src/ml/lsa.py for the full implementation.
server.registerTool(
  "semantic_search",
  {
    title: "Semantic Search",
    description:
      "Searches Sai Chintamani's certifications, projects, and roadmap " +
      "using a from-scratch Latent Semantic Analysis model (TF-IDF + " +
      "truncated SVD) rather than keyword matching -- e.g. querying " +
      "'agent based systems' will correctly surface MediReach AI even " +
      "though the query and the document don't share exact keywords.",
    inputSchema: {
      query: z.string().describe("Natural language search query"),
      top_n: z
        .number()
        .int()
        .min(1)
        .max(10)
        .optional()
        .describe("Number of results to return (default 5)"),
    },
  },
  async ({ query, top_n }) => {
    try {
      const result = await runSemanticSearch(query, top_n ?? 5);
      return {
        content: [{ type: "text", text: JSON.stringify(result, null, 2) }],
      };
    } catch (err) {
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({ error: err.message }, null, 2),
          },
        ],
        isError: true,
      };
    }
  }
);

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error("sai-roadmap-mcp server running on stdio");
}

main().catch((err) => {
  console.error("Fatal error in main():", err);
  process.exit(1);
});
