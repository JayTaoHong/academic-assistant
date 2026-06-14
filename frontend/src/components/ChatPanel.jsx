import {
  Avatar,
  Box,
  Button,
  Chip,
  CircularProgress,
  Paper,
  TextField,
  Typography,
} from '@mui/material';
import MenuBookIcon from '@mui/icons-material/MenuBook';
import AssessmentIcon from '@mui/icons-material/Assessment';
import PersonIcon from '@mui/icons-material/Person';
import RateReviewIcon from '@mui/icons-material/RateReview';
import SendIcon from '@mui/icons-material/Send';
import SmartToyIcon from '@mui/icons-material/SmartToy';
import AssistantMessage from './AssistantMessage';
import { parseStatusMeta } from '../constants/literature';

export default function ChatPanel({
  messages,
  input,
  loading,
  selectedLiterature,
  collapsedAnswers,
  messagesEndRef,
  onInputChange,
  onSend,
  onClearSelectedLiterature,
  onToggleAnswer,
  onOpenReview,
  onOpenEval,
}) {
  const selectedStatus = selectedLiterature?.parse_status || 'completed';
  const selectedStatusMeta = parseStatusMeta(selectedStatus);
  const selectedReady = !selectedLiterature || selectedStatus === 'completed';
  const sendDisabled = loading || !input.trim() || !selectedReady;

  return (
    <Box sx={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 300 }}>
      <Box sx={{ p: 2, borderBottom: 1, borderColor: 'divider', bgcolor: 'white', display: 'flex', alignItems: 'center', gap: 1 }}>
        <MenuBookIcon color="primary" sx={{ flexShrink: 0 }} />
        <Box sx={{ minWidth: 0, flex: 1 }}>
          <Typography variant="h6" component="span">智能科研辅助系统</Typography>
          {selectedLiterature && (
            <Chip
              label={`${selectedLiterature.title.substring(0, 30)}...`}
              size="small"
              color={selectedReady ? 'default' : selectedStatusMeta.color}
              onDelete={onClearSelectedLiterature}
              sx={{ ml: 1, maxWidth: 320 }}
            />
          )}
        </Box>
        <Button
          variant="outlined"
          size="small"
          startIcon={<AssessmentIcon />}
          onClick={onOpenEval}
          sx={{ flexShrink: 0 }}
        >
          质量检查
        </Button>
        <Button
          variant="outlined"
          size="small"
          startIcon={<RateReviewIcon />}
          onClick={onOpenReview}
          sx={{ flexShrink: 0 }}
        >
          文献综述
        </Button>
      </Box>

      <Box sx={{ flex: 1, p: 2, overflow: 'auto', bgcolor: 'grey.50' }}>
        {messages.length === 0 && (
          <Box sx={{ textAlign: 'center', mt: 10, color: 'text.secondary' }}>
            <MenuBookIcon sx={{ fontSize: 60, mb: 2, opacity: 0.3 }} />
            <Typography variant="h6">欢迎使用智能科研辅助系统</Typography>
            <Typography variant="body2">
              上传 PDF 论文，然后开始提问。我会基于文献内容为你解答。
            </Typography>
          </Box>
        )}

        {messages.map((msg, index) => (
          <Box
            key={index}
            sx={{
              display: 'flex',
              justifyContent: msg.role === 'user' ? 'flex-end' : 'flex-start',
              mb: 2,
            }}
          >
            {msg.role === 'assistant' && (
              <Avatar sx={{ bgcolor: 'primary.main', mr: 1, width: 32, height: 32 }}>
                <SmartToyIcon sx={{ fontSize: 18 }} />
              </Avatar>
            )}
            <Paper
              sx={{
                p: 2,
                maxWidth: '75%',
                bgcolor: msg.role === 'user' ? 'primary.main' : 'white',
                color: msg.role === 'user' ? 'white' : 'text.primary',
                borderRadius: 2,
              }}
            >
              {msg.role === 'assistant' ? (
                <AssistantMessage
                  msg={msg}
                  collapsed={Boolean(collapsedAnswers[index])}
                  onToggle={() => onToggleAnswer(index)}
                />
              ) : (
                <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', lineHeight: 1.7 }}>
                  {msg.text}
                </Typography>
              )}
            </Paper>
            {msg.role === 'user' && (
              <Avatar sx={{ bgcolor: 'grey.400', ml: 1, width: 32, height: 32 }}>
                <PersonIcon sx={{ fontSize: 18 }} />
              </Avatar>
            )}
          </Box>
        ))}

        {loading && (
          <Box sx={{ display: 'flex', justifyContent: 'flex-start', mb: 2 }}>
            <Avatar sx={{ bgcolor: 'primary.main', mr: 1, width: 32, height: 32 }}>
              <SmartToyIcon sx={{ fontSize: 18 }} />
            </Avatar>
            <Paper sx={{ p: 2, borderRadius: 2 }}>
              <CircularProgress size={20} />
            </Paper>
          </Box>
        )}
        <div ref={messagesEndRef} />
      </Box>

      <Box sx={{ p: 2, borderTop: 1, borderColor: 'divider', bgcolor: 'white' }}>
        {!selectedReady && (
          <Typography variant="caption" color="text.secondary" display="block" sx={{ mb: 0.75 }}>
            当前文献{selectedStatusMeta.label}，完成入库后可基于该文献提问。
          </Typography>
        )}
        <Box sx={{ display: 'flex', gap: 1 }}>
          <TextField
            fullWidth
            placeholder="输入你的问题..."
            value={input}
            onChange={(event) => onInputChange(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && !event.shiftKey && onSend()}
            disabled={loading || !selectedReady}
            size="small"
            multiline
            maxRows={4}
          />
          <Button
            variant="contained"
            onClick={onSend}
            disabled={sendDisabled}
            endIcon={<SendIcon />}
          >
            发送
          </Button>
        </Box>
      </Box>
    </Box>
  );
}
