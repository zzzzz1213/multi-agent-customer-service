import React from 'react';
import ReactMarkdown from 'react-markdown';
import {
  User,
  Bot,
  Brain,
  Users,
  Truck,
  PackageSearch,
  Wallet,
  AlertTriangle,
  BarChart3,
  Wrench,
  BadgeDollarSign,
  Calendar,
  ClipboardList,
  FileSearch,
} from 'lucide-react';
import ToolExecutionView from './ToolExecutionView';
import type { AgentToolCall, AgentThought, A2ARoutingMode } from '../services/api';

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  sources?: Array<{
    content: string;
    source: string;
    score?: number;
    excerpt?: string;
  }>;
  ragConfidence?: number;
  ragAnswerPolicy?: string;
  ragShouldEscalate?: boolean;
  // Agent mode fields
  isAgentResponse?: boolean;
  thoughts?: AgentThought[];
  toolCalls?: AgentToolCall[];
  iterations?: number;
  // Multi-agent fields
  isMultiAgentResponse?: boolean;
  agentName?: string;
  agentDisplayName?: string;
  routingMode?: A2ARoutingMode;
  parallelResults?: Array<{
    agent: string;
    agentDisplayName: string;
    response: string;
  }>;
  chainSteps?: Array<{
    agent: string;
    agentDisplayName: string;
    response: string;
    step: number;
  }>;
  intentLabels?: string[];
  taskPlan?: Array<{
    step: number;
    agent_id?: string;
    agent_name: string;
    task: string;
  }>;
  evidenceHints?: Record<string, string | number | boolean>;
  routingReasoning?: string;
  routingConfidence?: number;
  requiresCoordination?: boolean;
}

// Agent icons mapping
const AGENT_ICONS: Record<string, React.ElementType> = {
  travel_assistant: Truck,
  charging_manager: PackageSearch,
  billing_advisor: Wallet,
  emergency_support: AlertTriangle,
  data_analyst: BarChart3,
  maintenance_expert: Wrench,
  energy_advisor: BadgeDollarSign,
  scheduling_advisor: Calendar,
};

const AGENT_COLORS: Record<string, string> = {
  travel_assistant: 'bg-blue-500',
  charging_manager: 'bg-green-500',
  billing_advisor: 'bg-yellow-500',
  emergency_support: 'bg-red-500',
  data_analyst: 'bg-purple-500',
  maintenance_expert: 'bg-orange-500',
  energy_advisor: 'bg-emerald-500',
  scheduling_advisor: 'bg-indigo-500',
};

const AGENT_DISPLAY_NAMES: Record<string, string> = {
  travel_assistant: '物流助手',
  charging_manager: '订单管家',
  billing_advisor: '退款顾问',
  emergency_support: '投诉处理',
  data_analyst: '数据分析师',
  maintenance_expert: '质检专家',
  energy_advisor: '补偿顾问',
  scheduling_advisor: '排班顾问',
};

const getAgentDisplayName = (agentName: string) => AGENT_DISPLAY_NAMES[agentName] || agentName;

interface ChatMessageProps {
  message: Message;
}

const ChatMessage: React.FC<ChatMessageProps> = ({ message }) => {
  const isUser = message.role === 'user';
  const isAgent = message.isAgentResponse;
  const isMultiAgent = message.isMultiAgentResponse;

  // Get the appropriate icon for multi-agent responses
  const getAgentIcon = () => {
    if (isMultiAgent && message.agentName) {
      const IconComponent = AGENT_ICONS[message.agentName];
      if (IconComponent) {
        return <IconComponent className="w-5 h-5 text-white" />;
      }
    }
    if (isMultiAgent) {
      return <Users className="w-5 h-5 text-white" />;
    }
    if (isAgent) {
      return <Brain className="w-5 h-5 text-white" />;
    }
    return <Bot className="w-5 h-5 text-white" />;
  };

  // Get the appropriate background color
  const getAvatarColor = () => {
    if (isUser) return 'bg-primary-500';
    if (isMultiAgent && message.agentName) {
      return AGENT_COLORS[message.agentName] || 'bg-indigo-500';
    }
    if (isMultiAgent) return 'bg-indigo-500';
    if (isAgent) return 'bg-purple-500';
    return 'bg-green-500';
  };

  // Get the display name
  const getDisplayName = () => {
    if (isUser) return '您';
    if (isMultiAgent && message.agentDisplayName) {
      return message.agentDisplayName;
    }
    if (isMultiAgent) return '多智能体';
    if (isAgent) return 'Agent';
    return '智能客服';
  };

  // Get background color for message container
  const getContainerBg = () => {
    if (isUser) return 'bg-white';
    if (isMultiAgent) return 'bg-indigo-50';
    if (isAgent) return 'bg-purple-50';
    return 'bg-gray-50';
  };

  return (
    <div className={`flex gap-3 p-4 message-fade-in ${getContainerBg()}`}>
      {/* Avatar */}
      <div
        className={`flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center ${getAvatarColor()}`}
      >
        {isUser ? <User className="w-5 h-5 text-white" /> : getAgentIcon()}
      </div>

      {/* Content */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2 mb-1">
          <span className="font-medium text-gray-900">{getDisplayName()}</span>
          <span className="text-xs text-gray-400">
            {message.timestamp.toLocaleTimeString()}
          </span>
          {isAgent && message.iterations && (
            <span className="text-xs bg-purple-100 text-purple-700 px-1.5 py-0.5 rounded">
              {message.iterations} 轮推理
            </span>
          )}
          {isMultiAgent && message.routingMode && (
            <span className="text-xs bg-indigo-100 text-indigo-700 px-1.5 py-0.5 rounded">
              {message.routingMode === 'auto'
                ? '自动路由'
                : message.routingMode === 'parallel'
                ? '并行调用'
                : '串行调用'}
            </span>
          )}
        </div>

        <div className="prose prose-sm max-w-none text-gray-700">
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>

        {isMultiAgent && (
          <div className="mt-3 space-y-2">
            {(message.intentLabels?.length || message.routingReasoning || message.routingConfidence !== undefined) && (
              <div className="rounded-lg border border-indigo-100 bg-white p-3 text-xs text-gray-600">
                <div className="mb-2 flex items-center gap-2 font-medium text-indigo-700">
                  <FileSearch className="h-3.5 w-3.5" />
                  问题分诊
                </div>
                {message.intentLabels && message.intentLabels.length > 0 && (
                  <div className="mb-2 flex flex-wrap gap-1.5">
                    {message.intentLabels.map((label) => (
                      <span key={label} className="rounded bg-indigo-50 px-2 py-0.5 text-indigo-700">
                        {label}
                      </span>
                    ))}
                  </div>
                )}
                {message.routingReasoning && <p>{message.routingReasoning}</p>}
                {message.routingConfidence !== undefined && (
                  <div className="mt-2 text-gray-500">
                    路由置信度 {(message.routingConfidence * 100).toFixed(0)}%
                    {message.requiresCoordination ? ' · 需要多智能体协作' : ''}
                  </div>
                )}
              </div>
            )}

            {message.taskPlan && message.taskPlan.length > 0 && (
              <div className="rounded-lg border border-indigo-100 bg-white p-3 text-xs text-gray-600">
                <div className="mb-2 flex items-center gap-2 font-medium text-indigo-700">
                  <ClipboardList className="h-3.5 w-3.5" />
                  协作任务
                </div>
                <div className="space-y-1.5">
                  {message.taskPlan.map((task) => (
                    <div key={`${task.step}-${task.agent_name}`} className="flex gap-2">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
                        {task.step}
                      </span>
                      <div>
                        <span className="font-medium text-gray-700">
                          {getAgentDisplayName(task.agent_name)}
                        </span>
                        <span className="text-gray-500">：{task.task}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {message.evidenceHints && Object.keys(message.evidenceHints).length > 0 && (
              <div className="rounded-lg border border-amber-100 bg-amber-50 p-3 text-xs text-amber-800">
                <div className="mb-2 font-medium">演示证据线索</div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(message.evidenceHints).map(([key, value]) => (
                    <span key={key} className="rounded bg-white px-2 py-0.5">
                      {key}: {String(value)}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Tool Calls (Agent mode) */}
        {message.toolCalls && message.toolCalls.length > 0 && (
          <ToolExecutionView toolCalls={message.toolCalls} />
        )}

        {/* Sources */}
        {message.sources && message.sources.length > 0 && (
          <div className="mt-3 pt-3 border-t border-gray-200">
            <div className="flex items-center gap-2 mb-2">
              <div className="text-xs text-gray-500">参考来源</div>
              {message.ragConfidence !== undefined && (
                <span className="text-xs bg-gray-100 text-gray-600 px-1.5 py-0.5 rounded">
                  置信度 {(message.ragConfidence * 100).toFixed(0)}%
                </span>
              )}
              {message.ragShouldEscalate && (
                <span className="text-xs bg-amber-100 text-amber-700 px-1.5 py-0.5 rounded">
                  建议人工复核
                </span>
              )}
            </div>
            {message.ragAnswerPolicy && message.ragAnswerPolicy !== 'answer_from_evidence' && (
              <div className="mb-2 text-xs text-amber-700 bg-amber-50 border border-amber-100 rounded p-2">
                当前知识库证据可能不足，回答应保留不确定性并补充订单号、运单号、退款单号或凭证信息。
              </div>
            )}
            <div className="space-y-2">
              {message.sources.map((source, index) => (
                <div
                  key={index}
                  className="text-xs bg-gray-100 rounded p-2 text-gray-600"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium truncate">{source.source}</span>
                    {source.score !== undefined && (
                      <span className="shrink-0 text-gray-500">
                        score {source.score.toFixed(3)}
                      </span>
                    )}
                  </div>
                  <p className="mt-1 line-clamp-2">{source.excerpt || source.content}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default ChatMessage;
