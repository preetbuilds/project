import { type Prompt, type PromptAnswer, type CitingDomain, type DomainType, type SentimentType, type LLMEngine } from '@/types';

const API_BASE_URL = 'http://localhost:5001';

export interface DomainSource {
  domain: string;
  sharePercent: number;
  domainAuthority: number;
  type: DomainType;
  citationCount: number;
}

export interface LLMPresenceData {
  score: number;
  engines: Array<{
    engine: string;
    mentions: number;
    total_responses: number;
    score: number;
    weight: number;
    weighted_score: number;
  }>;
  weighted_average: number;
  total_engines: number;
}

export interface AuthorityReachData {
  score: number;
  authority_citations: number;
  total_citations: number;
  authority_percentage: number;
  citation_details: Array<{
    url: string;
    domain: string;
    is_authority: boolean;
    authority_domains_matched: string[];
  }>;
  high_authority_domains: string[];
}

export interface TopCitingDomainData {
  top_citing_domain: string;
  citation_count: number;
  total_citations: number;
  domain_percentage: number;
  all_domains: Array<[string, number]>;
  top_domain_citations: Array<{
    url: string;
    domain: string;
    prompt_text: string;
    position: number | string;
    sentiment_score: number;
  }>;
  domain_breakdown: {
    total_unique_domains: number;
    total_citations: number;
    top_5_domains: Array<[string, number]>;
  };
}

// API service functions
export const apiService = {
  async getAllPrompts(): Promise<Prompt[]> {
    const response = await fetch(`${API_BASE_URL}/get_all_prompts`);
    if (!response.ok) {
      throw new Error('Failed to fetch prompts');
    }
    return response.json();
  },

  async getLLMPresence(): Promise<LLMPresenceData> {
    const response = await fetch(`${API_BASE_URL}/llm-presence`);
    if (!response.ok) {
      throw new Error('Failed to fetch LLM presence data');
    }
    return response.json();
  },

  async getAuthorityReach(): Promise<AuthorityReachData> {
    const response = await fetch(`${API_BASE_URL}/authority-reach`);
    if (!response.ok) {
      throw new Error('Failed to fetch authority reach data');
    }
    return response.json();
  },

  async getTopCitingDomain(): Promise<TopCitingDomainData> {
    const response = await fetch(`${API_BASE_URL}/top-citing-domain`);
    if (!response.ok) {
      throw new Error('Failed to fetch top citing domain data');
    }
    return response.json();
  },

  async getMetrics() {
    const response = await fetch(`${API_BASE_URL}/metrics`);
    if (!response.ok) {
      throw new Error('Failed to fetch metrics');
    }
    return response.json();
  }
};

// Helper function to process domain sources from prompts data
export function processDomainSources(prompts: Prompt[]): DomainSource[] {
  const domainMap = new Map<string, {
    citationCount: number;
    totalPrompts: number;
    domainAuthority: number;
    type: string;
  }>();

  // Count citations per domain
  prompts.forEach(prompt => {
    prompt.answers.forEach(answer => {
      answer.citingDomains.forEach(citation => {
        const domain = citation.domain;
        if (!domainMap.has(domain)) {
          domainMap.set(domain, {
            citationCount: 0,
            totalPrompts: 0,
            domainAuthority: citation.domainAuthority,
            type: citation.type
          });
        }
        const domainData = domainMap.get(domain)!;
        domainData.citationCount++;
      });
    });
  });

  // Calculate total citations
  const totalCitations = Array.from(domainMap.values()).reduce((sum, data) => sum + data.citationCount, 0);

  // Convert to DomainSource array
  const domainSources: DomainSource[] = Array.from(domainMap.entries()).map(([domain, data]) => ({
    domain,
    sharePercent: Math.round((data.citationCount / totalCitations) * 100 * 100) / 100,
    domainAuthority: data.domainAuthority,
    type: data.type as 'owned' | 'earned' | 'competitor',
    citationCount: data.citationCount
  }));

  // Sort by share percentage (descending)
  return domainSources.sort((a, b) => b.sharePercent - a.sharePercent);
}
