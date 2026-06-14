import { Box, Button, List, Typography } from '@mui/material';
import AddIcon from '@mui/icons-material/Add';
import SessionItem from './SessionItem';

export default function SessionPanel({
  sessions,
  activeSessionId,
  onNewSession,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
}) {
  return (
    <>
      <Box sx={{ p: 2 }}>
        <Button
          variant="contained"
          startIcon={<AddIcon />}
          fullWidth
          onClick={onNewSession}
        >
          新对话
        </Button>
      </Box>

      <Box sx={{ flex: 1, overflow: 'auto' }}>
        <Typography variant="subtitle2" sx={{ px: 2, pt: 1.5, pb: 0.5, color: 'text.secondary' }}>
          对话历史
        </Typography>
        <List dense>
          {sessions.map((session) => (
            <SessionItem
              key={session.id}
              session={session}
              active={session.id === activeSessionId}
              onSelect={() => onSelectSession(session.id)}
              onRename={(newTitle) => onRenameSession(session.id, newTitle)}
              onDelete={() => onDeleteSession(session.id)}
            />
          ))}
        </List>
      </Box>
    </>
  );
}
