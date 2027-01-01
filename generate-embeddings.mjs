
import OpenAI from "openai";

// Node.js built-in file system module.
import fs from "node:fs/promises";

// Import our existing job descriptions.
import { jobs } from "./jobs.mjs";

// Initialize OpenAI.
const client = new OpenAI();

const MODEL = "text-embedding-3-small";

/**
 * Generate embeddings for all job descriptions
 * and save them locally for future searches.
 */
async function generateEmbeddings() {

  // Step 1: Prepare input text.
  const jobTexts = jobs.map(
    job => `${job.title}. ${job.description}`
  );

  // Step 2: Generate embeddings in one batch.
  const response = await client.embeddings.create({
    model: MODEL,
    input: jobTexts
  });

  // Step 3: Arrange embeddings in input order.
  const embeddings = response.data
    .sort((a, b) => a.index - b.index)
    .map(item => item.embedding);

  // Step 4: Attach an embedding to each job.
  const jobsWithEmbeddings = jobs.map(
    (job, index) => ({
      ...job,
      embedding: embeddings[index]
    })
  );

  // Step 5: Store model metadata along with data.
  const data = {
    model: MODEL,
    generatedAt: new Date().toISOString(),
    jobs: jobsWithEmbeddings
  };

  // Step 6: Convert data to JSON and save it.
  await fs.writeFile(
    "embeddings.json",
    JSON.stringify(data, null, 2),
    "utf8"
  );

  console.log("Embeddings saved successfully");

  console.log(
    "Total jobs indexed:",
    jobsWithEmbeddings.length
  );

  console.log(
    "Tokens used:",
    response.usage.total_tokens
  );
}

// Execute and handle potential errors.
generateEmbeddings().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
