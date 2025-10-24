import { BedrockRuntimeClient, InvokeModelCommand } from "@aws-sdk/client-bedrock-runtime";
import { DynamoDBClient } from "@aws-sdk/client-dynamodb";
import { DynamoDBDocumentClient, ScanCommand, BatchWriteCommand, GetCommand } from "@aws-sdk/lib-dynamodb";

const REGION = process.env.AWS_REGION || "ca-central-1";
const bedrockClient = new BedrockRuntimeClient({ region: REGION });
const dynamoClient = new DynamoDBClient({ region: REGION });
const docClient = DynamoDBDocumentClient.from(dynamoClient);

const REPORTS_TABLE = process.env.REPORTS_TABLE;
const EMBEDDINGS_TABLE = process.env.EMBEDDINGS_TABLE;

// Strip HTML tags and clean text
// Strip HTML tags and clean text
function stripHtml(html) {
  if (!html) return '';

  let cleaned = html;

  // 1. Convert block-level elements to double newlines (\n\n) to denote paragraphs
  // Target common block tags (p, div, h1-h6, li, etc.) and replace them with \n\n
  // Use a case-insensitive regex for robustness
  cleaned = cleaned.replace(/<\s*(p|div|h[1-6]|li|ul|ol|blockquote|br)\s*[^>]*>/gi, '\n\n');
  cleaned = cleaned.replace(/<\/\s*(p|div|h[1-6]|li|ul|ol|blockquote)\s*>/gi, '\n\n');

  // 2. Remove all remaining tags (inline elements, meta tags, etc.)
  cleaned = cleaned.replace(/<[^>]*>/g, ' ');

  // 3. Decode HTML entities
  cleaned = cleaned.replace(/&nbsp;/g, ' ');
  cleaned = cleaned.replace(/&amp;/g, '&');
  cleaned = cleaned.replace(/&lt;/g, '<');
  cleaned = cleaned.replace(/&gt;/g, '>');
  cleaned = cleaned.replace(/&quot;/g, '"');
  cleaned = cleaned.replace(/&#39;/g, "'");

  // 4. Collapse multiple newlines into a standard paragraph break (\n\n)
  // and multiple spaces/tabs into a single space
  cleaned = cleaned.replace(/\n\s*\n/g, '\n\n'); // Normalize multiple newlines/spaces into \n\n
  cleaned = cleaned.replace(/[ \t]+/g, ' ');   // Collapse remaining spaces/tabs
  
  return cleaned.trim();
}

// Chunk text into manageable pieces
function chunkText(text, maxChunkSize = 5000) {
  if (!text || text.length === 0) return [''];
  
  const chunks = [];
  
  // Split by double newlines (paragraphs) first
  const paragraphs = text.split(/\n\n+/);
  let currentChunk = '';
  
  for (const para of paragraphs) {
    // If adding this paragraph would exceed limit
    if ((currentChunk + para).length > maxChunkSize && currentChunk) {
      chunks.push(currentChunk.trim());
      currentChunk = para;
    } else {
      currentChunk += (currentChunk ? '\n\n' : '') + para;
    }
  }
  
  // Add the last chunk
  if (currentChunk) {
    chunks.push(currentChunk.trim());
  }
  
  return chunks.length > 0 ? chunks : [text];
}

// Calculate importance score based on date
// Formula: (year * 10000) + (month * 100) + day
// Newer reports = higher score
function calculateImportanceScore(year, month, day) {
  const y = parseInt(year) || 0;
  const m = parseInt(month) || 0;
  const d = parseInt(day) || 0;
  
  return (y * 10000) + (m * 100) + d;
}

// Generate embedding using Bedrock Titan
async function generateEmbedding(text) {
  // Titan v2 has a limit of ~25,000 characters
  const truncatedText = text.substring(0, 24000);
  
  const input = {
    modelId: "amazon.titan-embed-text-v2:0",
    contentType: "application/json",
    accept: "application/json",
    body: JSON.stringify({
      inputText: truncatedText,
      dimensions: 1024,
      normalize: true
    })
  };

  const command = new InvokeModelCommand(input);
  const response = await bedrockClient.send(command);
  const responseBody = JSON.parse(new TextDecoder().decode(response.body));
  
  return responseBody.embedding;
}

// Process a single essay/report
async function processReport(report) {
  const reportId = report.id?.S || report.id;

  const yearStart = Number(report.year?.N || report.year || 0);
  const monthStart = Number(report.month?.N || report.month || 0);
  const domStart = Number(report.dom?.N || report.dom || 0);

  // Optional fallback to _end if start is missing
  const year = yearStart || Number(report.year_end?.N || report.year_end || 0);
  const month = monthStart || Number(report.month_end?.N || report.month_end || 0);
  const dom = domStart || Number(report.dom_end?.N || report.dom_end || 0);

  // Compute recency score
  const recencyScore = (year * 1000) + (month * 50) + dom;

  const reportHtml = report.report?.S || report.report;
  if (!reportHtml) {
    console.log(`Skipping report ${reportId} - no report text found`);
    return 0;
  }

  const cleanText = stripHtml(reportHtml);

  const metadata = {
    id: reportId,
    recencyScore
  };

  // add other optional metadata...
  if (report.author?.S || report.author) metadata.author = report.author?.S || report.author;
  if (report.group?.S || report.group) metadata.group = report.group?.S || report.group;
  if (yearStart) metadata.year = yearStart;
  if (monthStart) metadata.month = monthStart;
  if (domStart) metadata.dom = domStart;
  if (report.year_end?.N || report.year_end) metadata.year_end = report.year_end?.N || report.year_end;
  if (report.month_end?.N || report.month_end) metadata.month_end = report.month_end?.N || report.month_end;
  if (report.dom_end?.N || report.dom_end) metadata.dom_end = report.dom_end?.N || report.dom_end;
  if (report.loc_end?.S || report.loc_end) metadata.location_end = report.loc_end?.S || report.loc_end;
  if (report.members?.L || report.members) {
    const membersList = report.members?.L?.map(m => m.S) || report.members || [];
    if (membersList.length > 0) metadata.members = membersList;
  }
  
  // Calculate importance score
  const importanceScore = calculateImportanceScore(
    metadata.year,
    metadata.month,
    metadata.dom
  );
  
  console.log(`  Importance score: ${importanceScore}`);
  
  // Chunk the text
  const chunks = chunkText(cleanText);
  
  // Generate embeddings for each chunk
  const items = [];
  for (let i = 0; i < chunks.length; i++) {
    try {
      const embedding = await generateEmbedding(chunks[i]);
      
      items.push({
        pk: `report#${reportId}`,
        sk: `chunk#${i.toString().padStart(3, '0')}`,
        reportId: reportId,
        chunkIndex: i,
        text: chunks[i],
        embedding: embedding,
        metadata: metadata,
        importanceScore: importanceScore, // NEW: Add importance score
        createdAt: new Date().toISOString()
      });
      
      // Small delay to avoid rate limits (100ms between requests)
      //await new Promise(resolve => setTimeout(resolve, 50));
      
    } catch (error) {
      console.error(`Error generating embedding for chunk ${i}:`, error);
      throw error;
    }
  }
  
  // Batch write to DynamoDB (max 25 items per batch)
  for (let i = 0; i < items.length; i += 25) {
    const batch = items.slice(i, i + 25);
    const putRequests = batch.map(item => ({
      PutRequest: { Item: item }
    }));
    
    try {
      await docClient.send(new BatchWriteCommand({
        RequestItems: {
          [EMBEDDINGS_TABLE]: putRequests
        }
      }));
      
    } catch (error) {
      console.error(`Error writing batch to DynamoDB:`, error);
      throw error;
    }
  }
  
  return items.length;
}

// Main Lambda handler
export const handler = async (event) => {
  try {
    console.log('Starting embedding generation');
    
    // Check if processing a single report or all reports
    const mode = event.mode || 'single';
    
    if (mode === 'all') {
      // Batch process all reports
      console.log('Starting batch processing of all reports');
      
      // Scan all reports with pagination
      //console.log('Scanning all reports from DynamoDB...');
      let reports = [];
      let lastEvaluatedKey = undefined;

      do {
        const scanResult = await docClient.send(new ScanCommand({
          TableName: REPORTS_TABLE,
          ExclusiveStartKey: lastEvaluatedKey
        }));
        
        reports = reports.concat(scanResult.Items);
        lastEvaluatedKey = scanResult.LastEvaluatedKey;
        
        console.log(`Scanned ${reports.length} reports so far...`);
      } while (lastEvaluatedKey);

      console.log(`Total reports found: ${reports.length}`);
      
      // Sort reports by year (oldest first for progress tracking)
      reports.sort((a, b) => {
        const yearA = parseInt(a.year?.N || a.year || 0);
        const yearB = parseInt(b.year?.N || b.year || 0);
        return yearA - yearB;
      });
      
      let processed = 0;
      let failed = 0;
      const failedIds = [];
      
      for (const report of reports) {
        try {
          const chunksProcessed = await processReport(report);
          processed++;
          console.log(`Progress: ${processed}/${reports.length} (${chunksProcessed} chunks)`);
        } catch (error) {
          const reportId = report.id?.S || report.id;
          console.error(`Failed to process report ${reportId}:`, error);
          failed++;
          failedIds.push(reportId);
        }
      }
      
      return {
        statusCode: 200,
        body: JSON.stringify({
          message: 'Batch processing complete',
          processed,
          failed,
          total: reports.length,
          failedIds: failedIds
        })
      };
      
    } else {
      // Process single report
      const reportId = event.reportId || JSON.parse(event.body || '{}').reportId;
      
      if (!reportId) {
        return {
          statusCode: 400,
          body: JSON.stringify({ error: 'reportId is required' })
        };
      }
      
      console.log(`Fetching report ${reportId}`);
      
      // New, efficient code for single report:
      const result = await docClient.send(new GetCommand({
        TableName: REPORTS_TABLE,
        Key: {
            id: reportId // Assuming 'id' is the primary key
        }
      }));

      if (!result.Item) {
        return {
            statusCode: 404,
            body: JSON.stringify({ error: 'Report not found' })
        };
      }

      const chunksProcessed = await processReport(result.Item);
      
      return {
        statusCode: 200,
        body: JSON.stringify({
          message: 'Report processed successfully',
          reportId,
          chunksProcessed
        })
      };
    }
    
  } catch (error) {
    console.error('Error:', error);
    return {
      statusCode: 500,
      body: JSON.stringify({ 
        error: error.message,
        stack: error.stack 
      })
    };
  }
};