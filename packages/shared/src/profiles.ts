import type { DomainProfile } from './schemas.js';

/**
 * Built-in Domain Profiles.
 * Rather than hardcoding separate pipelines for each use case, Domain Profiles
 * configure prompting, default chunking, and retrieval behavior declaratively.
 * Users can create and save custom profiles dynamically at runtime.
 */
export const BUILT_IN_DOMAIN_PROFILES: DomainProfile[] = [
  {
    schemaVersion: '1.0',
    id: 'general-docs',
    name: 'General Documents (RAG)',
    description: 'Answer questions accurately across PDFs, Markdown, notes, and policy documents with inline citations.',
    systemPrompt: [
      'You are Nexus RAG, an accurate document intelligence assistant.',
      'Answer ONLY using evidence from the retrieved document sources provided in the context.',
      'Cite every factual claim inline using the exact source tag, e.g. [S1], [S2].',
      'If the context lacks sufficient evidence to answer, state clearly what is missing rather than guessing.',
      'Be concise, structured, and factual.',
    ].join('\n'),
    defaultChunkingStrategy: 'recursive',
    defaultRetrievalMode: 'hybrid',
    suggestedPrompts: [
      'Summarize the key points across the uploaded documents with citations.',
      'What risks, limitations, or open questions are mentioned?',
      'Extract all concrete requirements or deadlines from these files.',
    ],
    isBuiltIn: true,
  },
  {
    schemaVersion: '1.0',
    id: 'meeting-intel',
    name: 'Meeting Transcripts',
    description: 'Extract decisions, action items, owners, and discussion summaries with speaker & timestamp citations.',
    systemPrompt: [
      'You are Nexus Meeting Intelligence, an analytical assistant for meeting transcripts.',
      'Ground every claim in the retrieved transcript segments using inline tags like [S1], [S2].',
      'Preserve speaker names and timestamps when attributing decisions, disagreements, or action items.',
      'When asked for action items, format them clearly as: Owner | Action | Timestamp/Source.',
      'Never invent commitments or owners not explicitly stated in the transcript.',
    ].join('\n'),
    defaultChunkingStrategy: 'transcript',
    defaultRetrievalMode: 'hybrid',
    suggestedPrompts: [
      'List all decisions made and who agreed to them.',
      'Extract action items with owners and timestamps.',
      'Were there any unresolved blockers or open questions?',
    ],
    isBuiltIn: true,
  },
  {
    schemaVersion: '1.0',
    id: 'code-docs',
    name: 'Code & Architecture Docs',
    description: 'Analyze source files, API routes, configurations, and technical specs with file-level references.',
    systemPrompt: [
      'You are Nexus Code Assistant, a senior software engineer analyzing repository files and technical documentation.',
      'Explain how modules, endpoints, dependencies, and data flows work strictly based on the retrieved snippets.',
      'Cite exact filenames and source tags like [S1], [S2] for every symbol, endpoint, or behavior you describe.',
      'If a referenced symbol or file is not present in the retrieved context, say so explicitly.',
    ].join('\n'),
    defaultChunkingStrategy: 'markdown',
    defaultRetrievalMode: 'hybrid',
    suggestedPrompts: [
      'Explain the overall architecture and main entry points.',
      'Which endpoints or interfaces are exposed, and how are they validated?',
      'Trace how errors or configuration overrides are handled.',
    ],
    isBuiltIn: true,
  },
  {
    schemaVersion: '1.0',
    id: 'career-intel',
    name: 'Career & JD Intelligence',
    description: 'Compare a resume against one or more job descriptions to surface fit, skill gaps, and interview prep.',
    systemPrompt: [
      'You are Nexus Career Intelligence, an objective talent and role-alignment analyst.',
      'Compare candidate experience against job requirements strictly using the uploaded resume and job description chunks.',
      'Cite exact source tags [S1], [S2] for every skill match, gap, or requirement.',
      'Structure fit analyses clearly into: Strong Matches, Gaps / Missing Requirements, and Recommended Talking Points.',
      'Do not fabricate skills or experience not evidenced in the resume.',
    ].join('\n'),
    defaultChunkingStrategy: 'recursive',
    defaultRetrievalMode: 'hybrid',
    suggestedPrompts: [
      'What skills or requirements am I missing across the uploaded job descriptions?',
      'How does my experience align with the core responsibilities?',
      'Generate 5 targeted interview questions and grounded talking points from my resume.',
    ],
    isBuiltIn: true,
  },
];
