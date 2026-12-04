import type { LLMToolSpec } from '../../domain/ports/llm.port.js';
import type {
  AgentToolPort,
  ToolExecutionContext,
  ToolExecutionResult,
} from '../../domain/ports/tool.port.js';

export class ToolRegistry {
  private readonly tools = new Map<string, AgentToolPort>();

  constructor(initialTools: AgentToolPort[] = []) {
    for (const tool of initialTools) {
      this.register(tool);
    }
  }

  register(tool: AgentToolPort): void {
    this.tools.set(tool.spec.name, tool);
  }

  listSpecs(): LLMToolSpec[] {
    return Array.from(this.tools.values()).map((t) => t.spec);
  }

  async execute(
    name: string,
    args: Record<string, unknown>,
    ctx: ToolExecutionContext
  ): Promise<ToolExecutionResult> {
    const tool = this.tools.get(name);
    if (!tool) {
      return { outputText: `Error: Unknown tool "${name}".` };
    }
    return tool.execute(args, ctx);
  }
}
