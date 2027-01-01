
import OpenAI from "openai";
import fs from "node:fs/promises";

import { jobs } from "./jobs.mjs";
import { cosineSimilarity } from "./utils.mjs";

const client = new OpenAI();

const MODEL = "text-embedding-3-small";

/**
 * Search against previously indexed job vectors.
 */
async function searchJobs(query, topK = 3) {

  // Step 1: Read saved embedding data.
  const fileContent = await fs.readFile(
    "embeddings.json",
    "utf8"
  );

  // Step 2: Convert JSON string into an object.
  const data = JSON.parse(fileContent);

  // Step 3: Verify model compatibility.
  if (data.model !== MODEL) {
    throw new Error(
      "Embedding model changed. Regenerate embeddings."
    );
  }

  // Step 4: Check whether source jobs changed.
  const getSource = job => ({
    id: job.id,
    title: job.title,
    description: job.description
  });

  const currentSource = JSON.stringify(
    jobs.map(getSource)
  );

  const indexedSource = JSON.stringify(
    data.jobs.map(getSource)
  );

  if (currentSource !== indexedSource) {
    throw new Error(
      "Job data changed. Regenerate embeddings."
    );
  }

  // Step 5: Generate ONLY the query embedding.
  const response = await client.embeddings.create({
    model: MODEL,
    input: query
  });

  const queryEmbedding =
    response.data[0].embedding;

  // Step 6: Compare query with saved vectors.
  const results = data.jobs.map(job => ({

    id: job.id,
    title: job.title,

    score: cosineSimilarity(
      queryEmbedding,
      job.embedding
    )

  }));

  // Step 7: Sort by similarity.
  results.sort((a, b) => b.score - a.score);

  console.log(
    "Query tokens used:",
    response.usage.total_tokens
  );

  // Step 8: Return top matching jobs.
  return results.slice(0, topK);
}

/**
 * Application entry point.
 */
async function main() {

  const query = process.argv.slice(2).join(" ")
    || "Senior Angular developer";

  console.log("Searching for:", query);

  const results = await searchJobs(query, 3);

  console.table(
    results.map(job => ({
      ID: job.id,
      Job: job.title,
      Similarity: job.score.toFixed(4)
    }))
  );
}

main().catch(error => {
  console.error("Search failed:", error.message);
  process.exitCode = 1;
});
