import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { MetricCard } from '@/components/MetricCard';
import { PromptsTable } from '@/components/PromptsTable';
import { PromptDetailDrawer } from '@/components/PromptDetailDrawer';
import { mockPrompts } from '@/data/seedData';
import { Prompt } from '@/types';
import axios from 'axios';

export default function Overview() {
  const navigate = useNavigate();
  const [selectedPrompt, setSelectedPrompt] = useState<Prompt | null>(null);
  const [prompts, setPrompts] = useState<Prompt[]>([]);
  const [metricData, setMetricData] = useState<any>(null);
  const [loadingPrompts, setLoadingPrompts] = useState<boolean>(true);
  const [loadingMetrics, setLoadingMetrics] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Fetch Metrics
  useEffect(() => {
    const fetchMetricData = async () => {
      try {
        setLoadingMetrics(true);
        const response = await axios.get('http://127.0.0.1:5001/metrics');
        setMetricData(response.data);
        setError(null);
      } catch (err: any) {
        console.error('Error fetching metric data:', err);
        setError('Failed to fetch metric data.');
      } finally {
        setLoadingMetrics(false);
      }
    };

    fetchMetricData();
  }, []);

  // Fetch Prompts
  useEffect(() => {
    const fetchPrompts = async () => {
      try {
        setLoadingPrompts(true);
        const response = await axios.get('http://127.0.0.1:5001/get_all_prompts');
        setPrompts(response.data);
        console.log(prompts)
        setError(null);
      } catch (err: any) {
        console.error('Error fetching prompts:', err);
        setError('Failed to fetch prompts.');
      } finally {
        setLoadingPrompts(false);
      }
    };

    fetchPrompts();
  }, []);

  return (
    <div className="space-y-8">
      {/* Overall Metrics */}
      <div>
        <h2 className="text-2xl font-bold mb-6">Overall Metrics</h2>
        {loadingMetrics && <p>Loading metrics...</p>}
        {metricData && !loadingMetrics && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-6">
            <MetricCard
              title="Visibility Score"
              value={metricData.visibilityScore}
              delta={metricData.visibilityDelta}
              sparklineData={metricData.sparklineData}
              description="How discoverable your brand is across LLM platforms"
              formula="0.5×PromptVis + 0.2×Authority + 0.2×Coverage + 0.1×Freshness"
              onClick={() => navigate('/visibility')}
            />
            <MetricCard
              title="Overall Ranking"
              value={`#${metricData.overallRanking}`}
              delta={metricData.rankingDelta}
              sparklineData={metricData.sparklineData}
              description="Average ranking position across all tracked prompts"
              formula="Avg(rank_per_prompt) weighted by prompt importance"
              onClick={() => navigate('/ranking')}
            />
            <MetricCard
              title="Top Answer Rate"
              value={`${metricData.topAnswerRate}%`}
              delta={metricData.topAnswerRateDelta}
              sparklineData={metricData.sparklineData}
              description="Percentage of prompts where you rank #1"
              formula="#1_ranks / total_prompts × 100"
              onClick={() => navigate('/ranking')}
            />
            <MetricCard
              title="Topic Sources"
              value={metricData.topicSources.length}
              delta={2}
              sparklineData={metricData.sparklineData}
              description="Number of high-authority domains citing your brand"
              formula="Unique domains with DA >= 70"
              onClick={() => navigate('/topics')}
            />
            <MetricCard
              title="Sentiment Score"
              value={metricData.sentimentScore.toFixed(2)}
              delta={Math.round(metricData.sentimentDelta * 100)}
              sparklineData={metricData.sparklineData}
              description="Overall sentiment of LLM mentions (-1 to 1)"
              formula="Avg(sentiment_per_mention) across all engines"
              onClick={() => navigate('/sentiment')}
            />
          </div>
        )}
      </div>

      {/* Prompts Table */}
      <div>
        <h2 className="text-2xl font-bold mb-6">Prompts Performance</h2>
        {loadingPrompts && <p>Loading prompts...</p>}
        {error && <p className="text-red-500">{error}</p>}
        {!loadingPrompts && !error && (
          <PromptsTable
            prompts={prompts}
            onPromptClick={setSelectedPrompt}
          />
        )}
      </div>

      {/* Prompt Detail Drawer */}
      <PromptDetailDrawer
        prompt={selectedPrompt}
        open={!!selectedPrompt}
        onClose={() => setSelectedPrompt(null)}
      />
    </div>
  );
}
