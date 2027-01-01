
import OpenAI from "openai";

// Initialize the OpenAI SDK.
// The key is read from OPENAI_API_KEY.
const client = new OpenAI();

/**
 * Convert input text into a learned
 * embedding using an AI model.
 *
 * @param {string} text
 * @returns {Promise<number[]>}
 */
async function generateEmbedding(text) {

  // Call the embeddings API.
  const response = await client.embeddings.create({
    model: "text-embedding-3-small",
    input: text,
    encoding_format: "float"
  });

  // Extract the numerical vector.
  return response.data[0].embedding;
}

async function main() {

  const text = "Angular is a frontend framework";

  const embedding = await generateEmbedding(text);

  console.log("Text:", text);

  console.log(
    "Dimensions:",
    embedding.length
  );

  console.log(
    "First 5 values:",
    embedding.slice(0, 5)
  );
}

// Handle possible network or API errors.
main().catch(error => {
  console.error("Embedding request failed:", error.message);
  process.exitCode = 1;
});
