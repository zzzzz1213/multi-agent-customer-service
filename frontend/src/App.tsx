import React, { useRef, useEffect, useState, useCallback } from 'react';
import {
  Database,
  RefreshCw,
  Info,
  MessageSquare,
  Settings,
  Brain,
  PanelLeftClose,
  PanelLeft,
  Zap,
  User,
  Users,
  Activity,
  BarChart3,
  ShoppingBag,
} from 'lucide-react';
import ChatMessage from './components/ChatMessage';
import ChatInput from './components/ChatInput';
import TypingIndicator from './components/TypingIndicator';
import KnowledgePanel from './components/KnowledgePanel';
import AgentPanel from './components/AgentPanel';
import ThinkingIndicator from './components/ThinkingIndicator';
import ModelConfigPanel from './components/ModelConfigPanel';
import ConversationHistory from './components/ConversationHistory';
import MemoryPanel from './components/MemoryPanel';
import MultiAgentPanel from './components/MultiAgentPanel';
import ServiceStatusDashboard from './components/ServiceStatusDashboard';
import MonitoringDashboard from './components/MonitoringDashboard';
import useAgentChat from './hooks/useAgentChat';
import useMultiAgentChat from './hooks/useMultiAgentChat';
import { systemApi, conversationApi } from './services/api';
import type { A2ARoutingMode, SystemInfo } from './services/api';
import type { Message } from './components/ChatMessage';

const SINGLE_AGENT_PROMPTS = [
  'ORDER-DELAYED-001 物流超时还没收到货，用户要求退款，帮我查处理口径',
  'REFUND-DISPUTE-001 退款金额有争议，需要知识库证据和人工复核建议',
  'SKU-QUALITY-001 商品质量问题怎么处理？请给出保守客服答复',
];

const MULTI_AGENT_PROMPTS = [
  'ORDER-DELAYED-001 物流超时且 REFUND-DISPUTE-001 退款有争议，请协同处理',
  'SKU-QUALITY-001 商品质量投诉升级，是否需要人工介入？',
  'TICKET-AFTERSALE-001 本周售后率、退款率和客服排班怎么安排？',
  '帮我查这个订单的物流轨迹，并说明是否满足超时补偿',
];

const App: React.FC = () => {
  const [userId, setUserId] = useState<string>(() => {
    // Try to get userId from localStorage or generate a new one
    const stored = localStorage.getItem('user_id');
    if (stored) return stored;
    const newId = `user_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    localStorage.setItem('user_id', newId);
    return newId;
  });

  const {
    messages,
    isLoading,
    error,
    useRag,
    setUseRag,
    agentMode,
    setAgentMode,
    useLangGraph,
    setUseLangGraph,
    conversationId,
    sendMessage,
    clearMessages,
    startNewConversation,
    loadConversation,
    thinkingSteps,
    currentStatus,
    currentStep,
  } = useAgentChat({
    useRag: true,
    agentMode: false,
    useLangGraph: true,
  });

  const [showKnowledgePanel, setShowKnowledgePanel] = useState(false);
  const [showSystemInfo, setShowSystemInfo] = useState(false);
  const [showModelConfig, setShowModelConfig] = useState(false);
  const [showMemoryPanel, setShowMemoryPanel] = useState(false);
  const [showServiceStatus, setShowServiceStatus] = useState(false);
  const [showMonitoring, setShowMonitoring] = useState(false);
  const [showSidebar, setShowSidebar] = useState(true);
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Multi-agent mode state
  const [isMultiAgentMode, setIsMultiAgentMode] = useState(false);
  const [routingMode, setRoutingMode] = useState<A2ARoutingMode>('auto');
  const [selectedAgents, setSelectedAgents] = useState<string[]>([]);

  // Multi-agent chat hook
  const {
    messages: multiAgentMessages,
    isLoading: isMultiAgentLoading,
    error: multiAgentError,
    currentAgent,
    currentStatus: multiAgentStatus,
    sendMessage: sendMultiAgentMessage,
    clearMessages: clearMultiAgentMessages,
  } = useMultiAgentChat();

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, multiAgentMessages]);

  // Fetch system info
  useEffect(() => {
    const fetchSystemInfo = async () => {
      try {
        const info = await systemApi.getInfo();
        setSystemInfo(info);
      } catch (err) {
        console.error('Failed to fetch system info:', err);
      }
    };
    fetchSystemInfo();
  }, []);

  const handleSend = (message: string) => {
    if (isMultiAgentMode) {
      sendMultiAgentMessage(message, routingMode, selectedAgents, false);  // Streaming not supported yet
    } else {
      sendMessage(message, agentMode); // Non-agent RAG uses full responses so evidence cards are available.
    }
  };

  // Get current messages based on mode
  const currentMessages: Message[] = isMultiAgentMode ? multiAgentMessages : messages;
  const currentIsLoading = isMultiAgentMode ? isMultiAgentLoading : isLoading;
  const currentError = isMultiAgentMode ? multiAgentError : error;

  // Handle clear messages based on mode
  const handleClearMessages = () => {
    if (isMultiAgentMode) {
      clearMultiAgentMessages();
    } else {
      clearMessages();
    }
  };


  const handleConfigUpdate = () => {
    // Refresh system info to reflect new config
    systemApi.getInfo().then(setSystemInfo).catch(console.error);
  };

  const handleSelectConversation = useCallback(async (convId: string) => {
    try {
      const detail = await conversationApi.getDetail(convId);
      const loadedMessages: Message[] = detail.messages.map((m, idx) => ({
        id: `loaded_${idx}_${Date.now()}`,
        role: m.role as 'user' | 'assistant',
        content: m.content,
        timestamp: m.timestamp ? new Date(m.timestamp) : new Date(),
      }));
      loadConversation(convId, loadedMessages);
    } catch (err) {
      console.error('Failed to load conversation:', err);
    }
  }, [loadConversation]);

  const handleNewConversation = useCallback(() => {
    startNewConversation();
  }, [startNewConversation]);

  const handleDeleteConversation = useCallback((convId: string) => {
    if (conversationId === convId) {
      startNewConversation();
    }
  }, [conversationId, startNewConversation]);

  const handleUserIdChange = useCallback((newUserId: string) => {
    setUserId(newUserId);
    localStorage.setItem('user_id', newUserId);
  }, []);

  return (
    <div className="flex h-screen bg-[#f4f6f8] text-slate-900">
      {/* Sidebar */}
      {showSidebar && (
        <div className="w-72 flex-shrink-0 border-r border-slate-200 bg-white flex flex-col">
          {/* Sidebar Header */}
          <div className="p-3 border-b border-slate-100 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="h-8 w-8 rounded-lg bg-emerald-50 flex items-center justify-center">
                <ShoppingBag className="w-4 h-4 text-emerald-600" />
              </div>
              <span className="font-semibold text-slate-950">电商售后工作台</span>
            </div>
            <button
              onClick={() => setShowSidebar(false)}
              className="p-1.5 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded"
            >
              <PanelLeftClose size={18} />
            </button>
          </div>

          {/* User Info */}
          <div className="p-3 border-b border-slate-100 bg-slate-50">
            <div className="flex items-center gap-2 text-sm">
              <User size={14} className="text-slate-400" />
              <span className="text-slate-600 truncate" title={userId}>
                {userId.substring(0, 20)}...
              </span>
            </div>
          </div>

          {/* Conversation History */}
          <div className="flex-1 overflow-hidden">
            <ConversationHistory
              currentConversationId={conversationId}
              onSelectConversation={handleSelectConversation}
              onNewConversation={handleNewConversation}
              onDeleteConversation={handleDeleteConversation}
            />
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Header */}
        <header className="bg-white/95 shadow-sm border-b border-slate-200">
          <div className="px-3 sm:px-5 py-3 flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3">
              {!showSidebar && (
                <button
                  onClick={() => setShowSidebar(true)}
                  className="p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg"
                >
                  <PanelLeft size={20} />
                </button>
              )}
              <div className="hidden sm:flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-lg bg-emerald-50">
                <ShoppingBag className="h-5 w-5 text-emerald-600" />
              </div>
              <div className="min-w-0">
                <h1 className="max-w-[42vw] truncate whitespace-nowrap text-base sm:text-lg font-semibold text-slate-950">
                  {conversationId ? '售后工单处理中' : '电商售后智能客服'}
                </h1>
                <p className="max-w-[52vw] truncate whitespace-nowrap text-xs text-slate-500">
                  {systemInfo
                    ? `${systemInfo.llm_info.provider} / ${systemInfo.llm_info.model}`
                    : '正在连接服务...'}
                </p>
              </div>
            </div>

            <div className="flex min-w-0 items-center justify-end gap-1.5 overflow-x-auto">
              {/* Mode indicators */}
              {isMultiAgentMode && (
                <div className="flex flex-shrink-0 items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-indigo-50 text-indigo-700 border border-indigo-100">
                  <Users className="w-3 h-3" />
                  协作处理 ({routingMode})
                </div>
              )}

              {!isMultiAgentMode && agentMode && (
                <button
                  onClick={() => setUseLangGraph(!useLangGraph)}
                  className={`flex flex-shrink-0 items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                    useLangGraph
                      ? 'bg-violet-50 text-violet-700 border-violet-100 hover:bg-violet-100'
                      : 'bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100'
                  }`}
                  title={useLangGraph ? '切换到 ReAct Agent' : '切换到 LangGraph Agent'}
                >
                  <Zap className="w-3 h-3" />
                  {useLangGraph ? 'LangGraph' : 'ReAct'}
                </button>
              )}

              {!isMultiAgentMode && !agentMode && (
                <div
                  className={`flex flex-shrink-0 items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border ${
                    useRag
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-100'
                      : 'bg-slate-50 text-slate-600 border-slate-200'
                  }`}
                >
                  <Database className="w-3 h-3" />
                  {useRag ? '知识库' : '无知识库'}
                </div>
              )}

              {/* Service Status button */}
              <button
                onClick={() => setShowServiceStatus(true)}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-blue-600 hover:bg-blue-50 rounded-lg transition-colors"
                title="服务状态"
              >
                <Activity className="w-5 h-5" />
              </button>

              {/* Monitoring button */}
              <button
                onClick={() => setShowMonitoring(true)}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-orange-600 hover:bg-orange-50 rounded-lg transition-colors"
                title="系统监控"
              >
                <BarChart3 className="w-5 h-5" />
              </button>

              {/* Memory Panel button */}
              <button
                onClick={() => setShowMemoryPanel(true)}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-violet-600 hover:bg-violet-50 rounded-lg transition-colors"
                title="长期记忆"
              >
                <Brain className="w-5 h-5" />
              </button>

              {/* Model Config button */}
              <button
                onClick={() => setShowModelConfig(true)}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors"
                title="模型配置"
              >
                <Settings className="w-5 h-5" />
              </button>

              {/* Knowledge Base button */}
              <button
                onClick={() => setShowKnowledgePanel(true)}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors"
                title="知识库管理"
              >
                <Database className="w-5 h-5" />
              </button>

              {/* System Info button */}
              <button
                onClick={() => setShowSystemInfo(!showSystemInfo)}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors"
                title="系统信息"
              >
                <Info className="w-5 h-5" />
              </button>

              {/* Clear chat button */}
              <button
                onClick={handleClearMessages}
                className="flex-shrink-0 p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors"
                title="清空对话"
              >
                <RefreshCw className="w-5 h-5" />
              </button>
            </div>
          </div>

          {/* System Info Panel */}
          {showSystemInfo && systemInfo && (
            <div className="px-4 pb-3">
              <div className="bg-slate-50 rounded-lg p-3 text-sm border border-slate-100">
                <div className="grid grid-cols-2 md:grid-cols-3 gap-2 text-slate-600">
                  <div>
                    <span className="text-slate-400">应用名称:</span> {systemInfo.app_name}
                  </div>
                  <div>
                    <span className="text-slate-400">版本:</span> {systemInfo.version}
                  </div>
                  <div>
                    <span className="text-slate-400">LLM提供商:</span>{' '}
                    {systemInfo.llm_info.provider}
                  </div>
                  <div>
                    <span className="text-slate-400">模型:</span> {systemInfo.llm_info.model}
                  </div>
                  <div>
                    <span className="text-slate-400">温度:</span>{' '}
                    {systemInfo.llm_info.temperature}
                  </div>
                  <div>
                    <span className="text-slate-400">状态:</span>{' '}
                    <span className="text-green-600">{systemInfo.status}</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </header>

        {/* Agent Panel (only show when not in multi-agent mode) */}
        {!isMultiAgentMode && (
          <AgentPanel
            isAgentMode={agentMode}
            onToggleAgentMode={setAgentMode}
            currentStep={currentStep}
            status={currentStatus}
          />
        )}

        {/* Multi-Agent Panel */}
        <MultiAgentPanel
          isMultiAgentMode={isMultiAgentMode}
          onToggleMultiAgentMode={(enabled) => {
            setIsMultiAgentMode(enabled);
            if (enabled) {
              // Disable agent mode when enabling multi-agent mode
              setAgentMode(false);
            }
          }}
          routingMode={routingMode}
          onRoutingModeChange={setRoutingMode}
          selectedAgents={selectedAgents}
          onSelectedAgentsChange={setSelectedAgents}
        />

        {/* Main Chat Area */}
        <main className="flex-1 overflow-hidden">
          <div className="h-full max-w-4xl mx-auto flex flex-col">
            {/* Messages */}
            <div className="flex-1 overflow-y-auto">
              {currentMessages.length === 0 ? (
                /* Welcome screen */
                <div className="h-full flex flex-col items-center justify-center text-center p-6 sm:p-8">
                  <div className={`w-16 h-16 rounded-2xl flex items-center justify-center mb-5 shadow-sm border ${
                    isMultiAgentMode ? 'bg-indigo-50 border-indigo-100' : 'bg-emerald-50 border-emerald-100'
                  }`}>
                    {isMultiAgentMode ? (
                      <Users className="w-8 h-8 text-indigo-500" />
                    ) : (
                      <MessageSquare className="w-8 h-8 text-emerald-600" />
                    )}
                  </div>
                  <h2 className="text-xl font-semibold text-slate-950 mb-2">
                    {isMultiAgentMode ? '电商售后协作处理' : '电商售后客服问答'}
                  </h2>
                  <p className="text-slate-500 max-w-xl mb-6 leading-7">
                    {isMultiAgentMode
                      ? routingMode === 'auto'
                        ? '系统会识别订单、物流、退款、商品质量和投诉线索，自动选择专业智能体协作处理。'
                        : routingMode === 'parallel'
                        ? '选择多个智能体同时分析同一个售后问题，适合退款争议、物流异常和投诉升级。'
                        : '按顺序执行智能体链路，适合先查订单、再复核退款、最后给出升级建议。'
                      : agentMode
                      ? useLangGraph
                        ? '当前为 LangGraph Agent 模式，适合演示任务规划、工具调用和处理过程。'
                        : '当前为 ReAct Agent 模式，适合展示逐步推理和工具执行。'
                      : useRag
                      ? '我会优先基于知识库证据回答，并在证据不足时提示补充订单号、运单号、退款单号或凭证。'
                      : '当前为普通对话模式，建议开启知识库以展示可信证据链。'}
                  </p>
                  <div className="space-y-3 text-sm text-slate-400">
                    <p className="font-medium text-slate-500">推荐演示问题</p>
                    <div className="flex max-w-2xl flex-wrap gap-2 justify-center">
                      {isMultiAgentMode ? (
                        MULTI_AGENT_PROMPTS.map(
                          (prompt) => (
                            <span
                              key={prompt}
                              onClick={() => handleSend(prompt)}
                              className="px-3 py-2 bg-white text-indigo-700 border border-indigo-100 rounded-lg cursor-pointer hover:bg-indigo-50 transition-colors shadow-sm"
                            >
                              {prompt}
                            </span>
                          )
                        )
                      ) : (
                        SINGLE_AGENT_PROMPTS.map(
                          (prompt) => (
                            <span
                              key={prompt}
                              onClick={() => handleSend(prompt)}
                              className="px-3 py-2 bg-white text-slate-700 border border-slate-200 rounded-lg cursor-pointer hover:border-emerald-200 hover:bg-emerald-50 transition-colors shadow-sm"
                            >
                              {prompt}
                            </span>
                          )
                        )
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                /* Message list */
                <div className="divide-y divide-gray-100">
                  {currentMessages.map((message) => (
                    <ChatMessage key={message.id} message={message} />
                  ))}
                  {currentIsLoading && !agentMode && !isMultiAgentMode && <TypingIndicator />}
                  <div ref={messagesEndRef} />
                </div>
              )}
            </div>

            {/* Agent Thinking Indicator */}
            {!isMultiAgentMode && agentMode && isLoading && (
              <ThinkingIndicator
                steps={thinkingSteps}
                currentStatus={currentStatus}
                isLoading={isLoading}
              />
            )}

            {/* Multi-Agent Status Indicator */}
            {isMultiAgentMode && isMultiAgentLoading && (
              <div className="px-4 py-3 bg-indigo-50 border-t border-indigo-100">
                <div className="flex items-center gap-3">
                  <div className="w-5 h-5 border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
                  <div>
                    <div className="text-sm font-medium text-indigo-700">
                      {multiAgentStatus || '正在处理...'}
                    </div>
                    {currentAgent && (
                      <div className="text-xs text-indigo-500">
                        当前智能体: {currentAgent}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* Error display */}
            {currentError && (
              <div className="px-4 py-2 bg-red-50 text-red-600 text-sm">
                {currentError}
              </div>
            )}

            {/* Input */}
            <ChatInput
              onSend={handleSend}
              disabled={currentIsLoading}
              useRag={useRag}
              onToggleRag={setUseRag}
            />
          </div>
        </main>
      </div>

      {/* Memory Panel Modal */}
      {showMemoryPanel && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50">
          <div className="bg-white rounded-xl shadow-xl w-full max-w-md h-[600px] flex flex-col">
            <div className="p-4 border-b flex items-center justify-between">
              <h2 className="text-lg font-semibold flex items-center gap-2">
                <Brain className="text-purple-500" />
                长期记忆管理
              </h2>
              <button
                onClick={() => setShowMemoryPanel(false)}
                className="p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg"
              >
                ×
              </button>
            </div>
            <div className="flex-1 overflow-hidden">
              <MemoryPanel
                userId={userId}
                onUserIdChange={handleUserIdChange}
              />
            </div>
          </div>
        </div>
      )}

      {/* Knowledge Panel Modal */}
      <KnowledgePanel
        isOpen={showKnowledgePanel}
        onClose={() => setShowKnowledgePanel(false)}
      />

      {/* Model Config Panel Modal */}
      <ModelConfigPanel
        isOpen={showModelConfig}
        onClose={() => setShowModelConfig(false)}
        onConfigUpdate={handleConfigUpdate}
      />

      {/* Service Status Dashboard Modal */}
      <ServiceStatusDashboard
        isOpen={showServiceStatus}
        onClose={() => setShowServiceStatus(false)}
      />

      {/* Monitoring Dashboard Modal */}
      <MonitoringDashboard
        isOpen={showMonitoring}
        onClose={() => setShowMonitoring(false)}
      />
    </div>
  );
};

export default App;
