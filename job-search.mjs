
import OpenAI from "openai";

// Import our sample job database.
import { jobs } from "./jobs.mjs";

// Import reusable similarity function.
import { cosineSimilarity } from "./utils.mjs";

// Initialize OpenAI using the API key.
const client = new OpenAI();

/**
 * Search jobs using real AI embeddings.
 *
 * @param {string} query - User search query
 * @param {number} topK - Maximum results
 */
async function searchJobs(query, topK = 3) {

  // Step 1: Convert each job into text.
  // Include title and description to provide
  // better context to the embedding model.
  const jobTexts = jobs.map(
    job => `${job.title}. ${job.description}`
  );

  // Step 2: Combine the search query
  // and all job descriptions.
  const inputs = [query, ...jobTexts];

  // Step 3: Generate embeddings in one batch.
  const response = await client.embeddings.create({
    model: "text-embedding-3-small",
    input: inputs
  });

  // Step 4: Extract embeddings in input order.
  const embeddings = response.data
    .sort((a, b) => a.index - b.index)
    .map(item => item.embedding);

  // The first embedding belongs to the query.
  const queryEmbedding = embeddings[0];

  // The remaining embeddings belong to jobs.
  const jobEmbeddings = embeddings.slice(1);

  // Step 5: Calculate similarity for each job.
  const rankedJobs = jobs.map((job, index) => {

    const score = cosineSimilarity(
      queryEmbedding,
      jobEmbeddings[index]
    );

    return {
      id: job.id,
      title: job.title,
      description: job.description,
      score
    };
  });

  // Step 6: Sort from highest to lowest score.
  rankedJobs.sort((a, b) => b.score - a.score);

  // Display API token usage.
  console.log(
    "Tokens used:",
    response.usage.total_tokens
  );

  // Step 7: Return the top K jobs.
  return rankedJobs.slice(0, topK);
}

/**
 * Main application entry point.
 */
async function main() {

  // Accept a search query from the terminal.
  const query = process.argv.slice(2).join(" ")
    || "Senior Angular React TypeScript developer";

  console.log("Searching for:", query);

  // Retrieve the top three matching jobs.
  const results = await searchJobs(query, 3);

  // Display the results in table format.
  console.table(
    results.map(job => ({
      ID: job.id,
      Job: job.title,
      Similarity: job.score.toFixed(4)
    }))
  );
}

// Handle API or application errors.
main().catch(error => {
  console.error("Search failed:", error.message);
  process.exitCode = 1;
});
